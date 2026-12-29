"""Clinician differential endpoint: most likely, expanded and can't-miss tiers."""

from __future__ import annotations

import logging
import time
from typing import Optional

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from app.api.admission import caller_quota, differential_pool
from app.api.errors import documented
from app.api.tenant import bind_tenant
from app.core import telemetry
from app.api.v1.endpoints.pipelines import get_two_stage
from app.medswin.differential import DifferentialResponse, DifferentialService

logger = logging.getLogger(__name__)
router = APIRouter()

class DifferentialRequest(BaseModel):
    presentation: str = Field(..., min_length=10, max_length=6000, description="Case presentation in free text.")
    user_id: str
    org_id: str
    session_id: Optional[str] = None
    patient_id: Optional[str] = None


@router.post(
    "",
    response_model=DifferentialResponse,
    responses=documented(
        429,
        "Too many differentials are running; retry after the Retry-After seconds.",
        headers={"Retry-After": {"schema": {"type": "integer"}, "description": "Seconds to wait"}},
    ),
)
async def differential(request: DifferentialRequest, http_request: Request):
    user_id, org_id = bind_tenant(http_request, request.user_id, request.org_id)
    from app.api.tenant import require_care_team

    await require_care_team(http_request, request.patient_id, org_id)
    caller_quota.check(user_id, "differential")
    started = time.perf_counter()
    try:
        # A differential costs about eight model calls: a full pool answers 429 rather than queue.
        async with differential_pool.slot("differential"):
            result = await DifferentialService(get_two_stage()).run(
                request.presentation, user_id, org_id, patient_id=request.patient_id, session_id=request.session_id
            )
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.error("differential failed: %s", exc, exc_info=True)
        telemetry.record("differential", "error", "failed", (time.perf_counter() - started) * 1000.0)
        raise HTTPException(status_code=500, detail="differential failed") from exc
    abstained = bool(getattr(result, "abstained", False))
    telemetry.record(
        "differential",
        "abstained" if abstained else "answered",
        result.reason or None,
        (time.perf_counter() - started) * 1000.0,
        degraded=result.degraded_mode,
    )
    return result
