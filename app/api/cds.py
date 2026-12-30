"""CDS Hooks discovery and the MedSwin evidence service."""

from __future__ import annotations

import time

from datetime import datetime, timezone
from typing import Any, Awaitable, Callable, Dict, List, Literal, Optional

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from app.api.admission import caller_quota, chat_pool
from app.api.errors import documented
from app.api.tenant import bind_tenant, fhir_id, subject_identity
from app.core import telemetry
from app.medswin.cds import SERVICE_ID, cards_from_chat, discovery, feedback_documents, missing_question_card
from app.safety.cards import MEDICATION_SERVICES, cards_from_check, check_order_hook

router = APIRouter()

ChatFunc = Callable[..., Awaitable[Any]]


_MAX_QUESTION_CHARS = 6000


class CdsContext(BaseModel):
    model_config = ConfigDict(extra="allow")
    patientId: Optional[str] = None
    userId: Optional[str] = None
    orgId: Optional[str] = None
    # The same 6,000-character ceiling as the chat route, which this route bypasses.
    question: Optional[str] = Field(default=None, max_length=_MAX_QUESTION_CHARS)


class CdsRequest(BaseModel):
    model_config = ConfigDict(extra="allow")
    hook: str
    hookInstance: str = Field(min_length=1)
    context: CdsContext = Field(default_factory=CdsContext)


async def default_cds_chat(
    question: str,
    user_id: str,
    org_id: str,
    patient_id: Optional[str],
    hook_instance: Optional[str] = None,
):
    """Run the two-stage gate. Tests replace this dependency."""
    from app.api.v1.endpoints.pipelines import get_two_stage

    return await get_two_stage().chat(
        query=question,
        user_id=user_id,
        org_id=org_id,
        patient_id=patient_id,
        constraints={},
        hook_instance=hook_instance,
    )


def get_cds_chat() -> ChatFunc:
    return default_cds_chat


class OverrideReason(BaseModel):
    model_config = ConfigDict(extra="allow")
    reason: Optional[Dict[str, Any]] = None
    userComment: Optional[str] = None


class FeedbackItem(BaseModel):
    model_config = ConfigDict(extra="allow")
    card: str = Field(min_length=1)
    outcome: Literal["accepted", "overridden"]
    acceptedSuggestions: List[Dict[str, Any]] = Field(default_factory=list)
    overrideReason: Optional[OverrideReason] = None
    outcomeTimestamp: Optional[str] = None


class FeedbackRequest(BaseModel):
    # A card answer is one clinician action; 100 items covers a batch without an unbounded body.
    feedback: List[FeedbackItem] = Field(min_length=1, max_length=100)


# Returns, per document, whether it was new; None means every document was new.
FeedbackFunc = Callable[[str, List[Dict[str, Any]]], Awaitable[Optional[List[bool]]]]
CardLookup = Callable[[str], Awaitable[Optional[Dict[str, Any]]]]


async def default_record_feedback(service_id: str, documents: List[Dict[str, Any]]) -> List[bool]:
    """Store CDS feedback once per feedback_key. This path does not call a model."""
    from app.core.database import get_database

    collection = get_database().cds_feedback
    inserted: List[bool] = []
    for document in documents:
        result = await collection.update_one(
            {"org_id": document.get("org_id"), "feedback_key": document["feedback_key"]},
            {"$setOnInsert": document},
            upsert=True,
        )
        inserted.append(result.upserted_id is not None)
    return inserted


def get_feedback_recorder() -> FeedbackFunc:
    return default_record_feedback


async def default_lookup_card(card_id: str) -> Optional[Dict[str, Any]]:
    """Return the trace for a card. The card id is the trace id."""
    from app.core.database import get_database

    return await get_database().traces.find_one({"trace_id": card_id})


def get_card_lookup() -> CardLookup:
    return default_lookup_card


@router.get("/cds-services")
async def cds_discovery() -> Dict[str, Any]:
    return discovery()


def _cds_caller(request: Request, body: CdsRequest) -> tuple[str, str]:
    token_user = str(getattr(request.state, "user_id", "") or "").strip()
    if token_user:
        token_org = str(getattr(request.state, "org_id", "") or "").strip()
        return bind_tenant(
            request,
            body.context.userId or token_user,
            (body.context.orgId or token_org).strip(),
        )
    user_id = subject_identity(body.context.userId or "") or "cds-client"
    org_id = (body.context.orgId or "cds").strip() or "cds"
    return user_id, org_id


@router.post(
    "/cds-services/{service_id}",
    responses=documented(
        429,
        "MedSwin is answering as many questions as it admits at once; retry after Retry-After seconds.",
        headers={"Retry-After": {"schema": {"type": "integer"}, "description": "Seconds to wait"}},
    ),
)
async def cds_service(
    service_id: str,
    body: CdsRequest,
    request: Request,
    chat: ChatFunc = Depends(get_cds_chat),
) -> Dict[str, Any]:
    if service_id in MEDICATION_SERVICES:
        expected_hook = MEDICATION_SERVICES[service_id]
        if body.hook != expected_hook:
            raise HTTPException(status_code=400, detail=f"This service expects the {expected_hook} hook")
        user_id, org_id = _cds_caller(request, body)
        from app.api.tenant import require_care_team

        await require_care_team(request, fhir_id(body.context.patientId or "") or None, org_id)
        extra = body.model_extra or {}
        prefetch = extra.get("prefetch") if isinstance(extra.get("prefetch"), dict) else {}
        context = body.context.model_dump()
        check = check_order_hook(context, prefetch)
        patient_id = fhir_id(body.context.patientId or "") or None
        return {"cards": cards_from_check(check, patient_id=patient_id, hook_instance=body.hookInstance)}
    if service_id != SERVICE_ID:
        raise HTTPException(status_code=404, detail="Unknown CDS service")
    if body.hook != "patient-view":
        raise HTTPException(status_code=400, detail="This service expects the patient-view hook")
    user_id, org_id = _cds_caller(request, body)
    from app.api.tenant import require_care_team

    await require_care_team(request, fhir_id(body.context.patientId or "") or None, org_id)
    caller_quota.check(user_id, "cds-hooks")
    extra = body.context.model_extra or {}
    question = " ".join((body.context.question or str(extra.get("clinicalQuestion") or "")).split())
    if len(question) > _MAX_QUESTION_CHARS:
        # The same limit as context.question, which clinicalQuestion bypassed (API audit F-06).
        raise HTTPException(status_code=422, detail=f"The clinical question is longer than {_MAX_QUESTION_CHARS} characters.")
    if not question:
        return {"cards": [missing_question_card(fhir_id(body.context.patientId or "") or None)]}
    patient_id = fhir_id(body.context.patientId or "") or None
    started = time.perf_counter()
    try:
        async with chat_pool.slot("cds-hooks"):
            response = await chat(
                question=question,
                user_id=user_id,
                org_id=org_id,
                patient_id=patient_id,
                hook_instance=body.hookInstance,
            )
    except Exception:
        telemetry.record("cds-hooks", "error", "failed", (time.perf_counter() - started) * 1000.0)
        raise
    cards = cards_from_chat(response, hook_instance=body.hookInstance, patient_id=patient_id, question=question)
    telemetry.record("cds-hooks", "answered" if cards else "abstained", None if cards else "no card", (time.perf_counter() - started) * 1000.0)
    return {"cards": cards}


@router.post("/cds-services/{service_id}/feedback")
async def cds_feedback(
    service_id: str,
    body: FeedbackRequest,
    request: Request,
    record: FeedbackFunc = Depends(get_feedback_recorder),
    lookup: CardLookup = Depends(get_card_lookup),
) -> Dict[str, Any]:
    if service_id != SERVICE_ID:
        raise HTTPException(status_code=404, detail="Unknown CDS service")
    token_user = str(getattr(request.state, "user_id", "") or "").strip()
    if not token_user:
        raise HTTPException(status_code=401, detail="Feedback requires a signed caller")
    token_org = str(getattr(request.state, "org_id", "") or "").strip()
    user_id, org_id = bind_tenant(request, token_user, token_org)
    for item in body.feedback:
        trace = await lookup(item.card)
        owner = subject_identity(str((trace or {}).get("user_id") or ""))
        owner_org = str((trace or {}).get("org_id") or "")
        if not trace or owner != subject_identity(user_id) or owner_org != org_id:
            raise HTTPException(status_code=403, detail="The card does not belong to this caller")
    recorded_at = datetime.now(timezone.utc).isoformat()
    documents = feedback_documents(
        service_id,
        body.feedback,
        recorded_at,
        user_id=user_id,
        org_id=org_id,
    )
    inserted = await record(service_id, documents)
    if not isinstance(inserted, list) or len(inserted) != len(documents):
        inserted = [True] * len(documents)
    for document, new in zip(documents, inserted):
        if new:
            # The override rate is the post-market signal; a replay must not raise it.
            telemetry.record_feedback(document.get("outcome"), document.get("override_code"))
    return {}
