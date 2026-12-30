"""Clinician feedback on an answer from the web pages (UI audit F10).

The CDS Hooks feedback route needs a signed EHR caller. This route takes the same identity as chat
(the token when auth is on; otherwise the body, from this machine only) and writes to the same
cds_feedback collection, keyed so a double click or retry stores one row and counts one override.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from app.api.cds import FeedbackItem, OverrideReason, get_feedback_recorder
from app.api.tenant import bind_tenant, subject_identity
from app.core import telemetry
from app.medswin.cds import feedback_documents
from app.repositories.traces import TraceRepository

router = APIRouter()

WEB_SERVICE_ID = "medswin-web"
OVERRIDE_SYSTEM = "https://medswin.local/override-reason"
# Coded so the override rate can be read by reason; the clinician may add a comment.
OVERRIDE_REASONS: Dict[str, str] = {
    "not-relevant": "Not relevant to this patient",
    "evidence-misread": "The evidence was misread or is wrong",
    "outdated": "Out of date or superseded guidance",
    "already-addressed": "Already addressed",
    "patient-preference": "Patient preference or circumstances",
    "other": "Other",
}

TraceLookup = Callable[[str, str], Awaitable[Optional[Dict[str, Any]]]]


async def default_trace_lookup(trace_id: str, org_id: str) -> Optional[Dict[str, Any]]:
    return await TraceRepository().get_by_id(trace_id, org_id)


def get_trace_lookup() -> TraceLookup:
    return default_trace_lookup


class AnswerFeedback(BaseModel):
    user_id: str = Field(min_length=1, max_length=200)
    org_id: str = Field(min_length=1, max_length=200)
    outcome: Literal["accepted", "overridden"]
    reason_code: Optional[Literal[tuple(OVERRIDE_REASONS)]] = None  # type: ignore[valid-type]
    comment: Optional[str] = Field(None, max_length=500)
    # Set once by the page for one decision, so a retry is recognised as the same feedback.
    outcome_timestamp: Optional[str] = Field(None, max_length=40)


@router.post("/{trace_id}/feedback")
async def answer_feedback(
    trace_id: str,
    body: AnswerFeedback,
    request: Request,
    record=Depends(get_feedback_recorder),
    lookup: TraceLookup = Depends(get_trace_lookup),
) -> Dict[str, Any]:
    user_id, org_id = bind_tenant(request, body.user_id, body.org_id)
    if body.outcome == "overridden" and not body.reason_code:
        raise HTTPException(status_code=422, detail="An override needs a reason")
    trace = await lookup(trace_id, org_id)
    if not trace or subject_identity(str(trace.get("user_id") or "")) != subject_identity(user_id):
        raise HTTPException(status_code=404, detail="Trace not found")
    reason = None
    if body.outcome == "overridden":
        reason = OverrideReason(
            reason={"code": body.reason_code, "system": OVERRIDE_SYSTEM, "display": OVERRIDE_REASONS[body.reason_code]},
            userComment=body.comment,
        )
    item = FeedbackItem(
        card=trace_id,
        outcome=body.outcome,
        overrideReason=reason,
        outcomeTimestamp=body.outcome_timestamp or datetime.now(timezone.utc).isoformat(),
    )
    documents: List[Dict[str, Any]] = feedback_documents(
        WEB_SERVICE_ID, [item], datetime.now(timezone.utc).isoformat(), user_id=user_id, org_id=org_id
    )
    inserted = await record(WEB_SERVICE_ID, documents)
    new = bool(inserted[0]) if isinstance(inserted, list) and inserted else True
    if new:
        telemetry.record_feedback(documents[0].get("outcome"), documents[0].get("override_code"))
    return {"recorded": True, "duplicate": not new}

