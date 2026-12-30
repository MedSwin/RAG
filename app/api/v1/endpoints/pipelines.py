"""Version-2 unified pipeline API: naive, two-stage, and full."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import time
from hashlib import sha256
from datetime import datetime
from typing import Any, AsyncIterator, Dict, List, Optional, Set
from uuid import uuid4

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from app.api.versioning import CONTRACT_VERSION
from app.api.admission import caller_quota, chat_pool
from app.api.chat_runs import RunIdInUse, cancel_run, discard_run, follow, get_run, start_run
from app.api.errors import documented, problem
from app.api.tenant import bind_org, bind_tenant, fhir_id, require_operator, subject_identity
from app.core import progress, telemetry
from app.core.config import settings
from app.medswin.audit import audit_event
from app.medswin.basis import build_basis
from app.medswin.trace_export import export_trace
from app.medswin.naive import NaiveRAGOrchestrator
from app.medswin.orchestrator import TRACE_WRITE_TIMEOUT_S, MedSwinOrchestrator, apply_medication_rules
from app.repositories.chunks import ChunkRepository
from app.repositories.sessions import SessionRepository
from app.repositories.traces import TraceRepository
from app.schemas import (
    AnswerArtifact,
    AuditTrace,
    ChatResponse,
    EvidenceBundle,
    PipelineId,
    PolicyAction,
    PolicyDecision,
)
from app.services.adapters.embedding import EmbeddingClient
from app.services.medswin.governance import redact_phi_payload, redact_phi_text, redacted_trace_summary

logger = logging.getLogger(__name__)
router = APIRouter()


class ChatConstraints(BaseModel):
    """Allowed client constraints. Ablation switches are intentionally absent."""

    model_config = ConfigDict(extra="forbid")
    clinical_scope: Optional[str] = None
    required_facets: Optional[List[Dict[str, Any]]] = None
    source_policy: Optional[str] = None
    min_evidence_grade: Optional[float] = None
    timeframe: Optional[Any] = None
    specialties: Optional[List[str]] = None
    ranking_depth: int = Field(20, ge=1, le=20)
    top_k: Optional[int] = Field(None, ge=1, le=20)


class BenchmarkContext(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset: str
    case_id: str
    question_type: Optional[str] = None
    response_schema: str = "bioasq"


class PipelineChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    # Same ceiling as a differential presentation. An unbounded query costs embedding, rerank and
    # gate work before any check, and no clinical question needs more.
    query: str = Field(min_length=1, max_length=6000)
    user_id: str
    org_id: str
    session_id: Optional[str] = None
    patient_id: Optional[str] = None
    run_id: Optional[str] = Field(None, min_length=1, max_length=80)
    constraints: Optional[ChatConstraints] = None
    benchmark: Optional[BenchmarkContext] = None

    def constraint_dict(self) -> Dict[str, Any]:
        return self.constraints.model_dump(exclude_none=True) if self.constraints else {}


class CompareRequest(PipelineChatRequest):
    pipelines: List[PipelineId] = Field(default_factory=lambda: [PipelineId.NAIVE, PipelineId.TWO_STAGE, PipelineId.FULL])


class CompareResponse(BaseModel):
    query: str
    results: Dict[str, ChatResponse]
    adjacent_diffs: Dict[str, Dict[str, Any]]


_naive: Optional[NaiveRAGOrchestrator] = None
_two_stage: Optional[MedSwinOrchestrator] = None
_full: Optional[MedSwinOrchestrator] = None


def _assert_benchmark_allowed(request: PipelineChatRequest) -> None:
    if request.benchmark and not settings.SYSTEM_EVAL_MODE:
        raise HTTPException(status_code=403, detail="Benchmark request metadata requires SYSTEM_EVAL_MODE=true")


def get_naive() -> NaiveRAGOrchestrator:
    global _naive
    if _naive is None:
        _naive = NaiveRAGOrchestrator(embedding_client=EmbeddingClient(settings.active_embedding_url()))
    return _naive


def get_two_stage() -> MedSwinOrchestrator:
    global _two_stage
    if _two_stage is None:
        _two_stage = MedSwinOrchestrator(pipeline=PipelineId.TWO_STAGE)
    return _two_stage


def get_full() -> MedSwinOrchestrator:
    global _full
    if _full is None:
        _full = MedSwinOrchestrator(pipeline=PipelineId.FULL)
    return _full


def _orchestrator(pipeline: PipelineId):
    if pipeline == PipelineId.NAIVE:
        return get_naive()
    if pipeline == PipelineId.TWO_STAGE:
        return get_two_stage()
    return get_full()


def _bound_chat(http_request: Request, request: PipelineChatRequest) -> PipelineChatRequest:
    user_id, org_id = bind_tenant(http_request, request.user_id, request.org_id)
    if user_id == request.user_id and org_id == request.org_id:
        return request
    return request.model_copy(update={"user_id": user_id, "org_id": org_id})


async def _bound_patient_chat(http_request: Request, request: PipelineChatRequest) -> PipelineChatRequest:
    from app.api.tenant import require_care_team

    request = _bound_chat(http_request, request)
    await require_care_team(http_request, request.patient_id, request.org_id)
    return request


async def _chat(pipeline: PipelineId, request: PipelineChatRequest) -> ChatResponse:
    _assert_benchmark_allowed(request)
    instance = _orchestrator(pipeline)
    kwargs = dict(
        query=request.query,
        user_id=request.user_id,
        org_id=request.org_id,
        session_id=request.session_id,
        patient_id=request.patient_id,
        constraints=request.constraint_dict(),
        benchmark=request.benchmark.model_dump() if request.benchmark else None,
    )
    if pipeline == PipelineId.NAIVE:
        kwargs["top_k"] = request.constraints.top_k if request.constraints else None
    started = time.perf_counter()
    try:
        response = await instance.chat(**kwargs)
    except Exception:
        telemetry.record(pipeline.value, "error", "failed", (time.perf_counter() - started) * 1000.0)
        raise
    abstained = bool(response.answer_artifact and response.answer_artifact.abstained) or bool(
        response.policy_decision and not response.policy_decision.passed
    )
    # A pipeline failure the orchestrator caught (degraded error) is an error, not an abstention.
    failed = bool((getattr(response, "degraded_mode", None) or {}).get("error"))
    telemetry.record(
        pipeline.value,
        "error" if failed else "abstained" if abstained else "answered",
        (response.policy_decision.reason if response.policy_decision else None) or response.answer,
        (time.perf_counter() - started) * 1000.0,
        degraded=getattr(response, "degraded_mode", None),
    )
    passages = (response.evidence_bundle.passages if response.evidence_bundle else None) or []
    scores = [p.calibrated_score for p in passages if p.calibrated_score is not None]
    telemetry.record_quality(
        pipeline.value,
        max(scores) if scores else None,
        (response.answer_provenance.unsupported_claims if response.answer_provenance else None),
    )
    response.release = telemetry.release_stamp()
    response.basis = build_basis(response, request.query, patient_requested=bool(request.patient_id))
    return response


_BUSY = documented(
    429,
    "MedSwin is answering as many questions as it admits at once; retry after Retry-After seconds.",
    headers={"Retry-After": {"schema": {"type": "integer"}, "description": "Seconds to wait"}},
)

_FAILED_TURN_TEXT = "The evidence check failed before a decision was recorded."


async def _record_failed_turn(
    pipeline: PipelineId, request: PipelineChatRequest, exc: BaseException
) -> tuple[str, Optional[Dict[str, Any]], str, Dict[str, bool]]:
    """Run the fixed medication rules and store an audit trace for a turn that raised before it returned.

    Returns the trace id, the medication safety record (None when the rules could not run), the answer
    text (with any alert leading it) and the degraded flags. Each step is best effort: a failure is
    flagged, and the caller still gets a response (API-01, API-02).
    """
    trace_id = str(uuid4())
    degraded: Dict[str, bool] = {"error": True}
    answer = _FAILED_TURN_TEXT
    trace = AuditTrace(
        trace_id=trace_id,
        session_id=request.session_id or str(uuid4()),
        user_id=request.user_id,
        org_id=request.org_id,
        query=request.query,
        patient_id=request.patient_id,
        pipeline=pipeline,
        final_answer=_FAILED_TURN_TEXT,
        error_type=type(exc).__name__,
        completed_at=datetime.utcnow(),
        degraded_mode=degraded,
    )
    medication_safety: Optional[Dict[str, Any]] = None
    try:
        answer, _check = await apply_medication_rules(
            ChunkRepository(),
            request.query,
            _FAILED_TURN_TEXT,
            request.patient_id,
            request.org_id,
            trace,
            degraded,
            check_text=request.query,
        )
        medication_safety = trace.medication_safety
    except Exception as check_exc:  # noqa: BLE001
        logger.warning("Medication rules failed after a failed turn: %s", type(check_exc).__name__)
        degraded["medication_rules"] = True
    trace.final_answer = answer
    trace.degraded_mode = degraded
    trace.release = telemetry.release_stamp()
    try:
        await asyncio.wait_for(TraceRepository().create(trace, request.org_id), TRACE_WRITE_TIMEOUT_S)
    except Exception as store_exc:  # noqa: BLE001
        logger.error("Trace for a failed turn was not stored: %s", type(store_exc).__name__)
        degraded["trace"] = True
    return trace_id, medication_safety, answer, degraded


@router.post("/{pipeline}/chat", response_model=ChatResponse, responses=_BUSY)
async def pipeline_chat(pipeline: PipelineId, request: PipelineChatRequest, http_request: Request):
    request = await _bound_patient_chat(http_request, request)
    caller_quota.check(request.user_id, pipeline.value)
    try:
        async with chat_pool.slot(pipeline.value):
            return await _chat(pipeline, request)
    except HTTPException:
        raise
    except Exception as exc:  # noqa: BLE001
        logger.error("%s pipeline failed: %s", pipeline.value, exc, exc_info=True)
        # The status stays 500. The body still carries the medication alert and the stored trace id.
        trace_id, medication_safety, _answer, _degraded = await _record_failed_turn(pipeline, request, exc)
        return problem(
            http_request,
            500,
            f"{pipeline.value} pipeline failed",
            medication_safety=medication_safety,
            trace_id=trace_id,
        )


_KEEP_ALIVE_S = 15.0
# The event loop keeps only weak references to tasks, so running streams are held here.
_stream_tasks: Set[asyncio.Task] = set()


def _run_fingerprint(request: "PipelineChatRequest") -> str:
    """Digest of what the run answers, so a reused run_id cannot replay another question's answer."""
    payload = {"query": request.query, "constraints": request.constraint_dict()}
    return sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def _sse(event: str, data: str) -> str:
    return f"event: {event}\ndata: {data}\n\n"


async def _stream_chat(pipeline: PipelineId, request: PipelineChatRequest) -> AsyncIterator[str]:
    """Start one chat and return its events. Raises before any event when the pool is full.

    The worker task owns the pool slot, so the slot is given back even when the caller leaves
    before the first event is read. A numbered run keeps the worker after the caller leaves.
    """
    try:
        run = (
            start_run(
                request.run_id,
                request.user_id,
                request.org_id,
                pipeline.value,
                request.patient_id,
                fingerprint=_run_fingerprint(request),
            )
            if request.run_id
            else None
        )
    except RunIdInUse as exc:
        raise HTTPException(status_code=409, detail="That run_id is already in use. Send a new one.") from exc
    if run and run.task:
        return follow(run)

    events: asyncio.Queue = asyncio.Queue()
    admitted: asyncio.Future = asyncio.get_running_loop().create_future()

    def send(event: str, data: Dict[str, Any]) -> None:
        packed = _sse(event, json.dumps(data, ensure_ascii=False))
        if run:
            run.append(packed)
        else:
            events.put_nowait(packed)

    def fail(status: int, detail: Any) -> None:
        send("error", {"detail": detail, "status": status, "retryable": status == 429 or status >= 500})

    async def work() -> None:
        try:
            async with chat_pool.slot(pipeline.value):
                admitted.set_result(None)
                with progress.listening(send):
                    progress.status("understanding")
                    response = await _chat(pipeline, request)
                final = _sse("final", response.model_dump_json(by_alias=True))
                if run:
                    run.append(final)
                else:
                    events.put_nowait(final)
        except asyncio.CancelledError:
            if run:
                run.append(_sse("error", json.dumps({"detail": "The answer was stopped.", "status": 499, "retryable": True})))
            raise
        except Exception as exc:  # noqa: BLE001
            if not admitted.done():
                # Refused before the stream opened, so the caller still gets a normal HTTP status.
                admitted.set_exception(exc)
            elif isinstance(exc, HTTPException):
                fail(exc.status_code, exc.detail)
            else:
                logger.error("%s pipeline failed: %s", pipeline.value, exc, exc_info=True)
                fail(500, f"{pipeline.value} pipeline failed")
        finally:
            if run:
                run.finish()
            else:
                events.put_nowait(None)

    task = asyncio.create_task(work())
    _stream_tasks.add(task)
    task.add_done_callback(_stream_tasks.discard)
    if run:
        run.task = task
    try:
        await admitted
    except asyncio.CancelledError:
        task.cancel()
        raise
    except Exception:
        if run:
            discard_run(run.run_id)
        raise

    if run:
        return follow(run)

    async def read() -> AsyncIterator[str]:
        try:
            while True:
                try:
                    item = await asyncio.wait_for(events.get(), _KEEP_ALIVE_S)
                except asyncio.TimeoutError:
                    yield ": keep-alive\n\n"
                    continue
                if item is None:
                    return
                yield item
        finally:
            task.cancel()

    return read()


@router.post(
    "/{pipeline}/chat/stream",
    response_class=StreamingResponse,
    responses={
        **_BUSY,
        **documented(409, "The run_id already names another caller's run or another pipeline's."),
        200: {
            "description": "Server-sent events: status, one checked answer delta, then one final (a ChatResponse) or one error.",
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
        },
    },
)
async def pipeline_chat_stream(pipeline: PipelineId, request: PipelineChatRequest, http_request: Request):
    request = await _bound_patient_chat(http_request, request)
    _assert_benchmark_allowed(request)
    caller_quota.check(request.user_id, f"{pipeline.value}-stream")
    events = await _stream_chat(pipeline, request)
    headers = {"X-Accel-Buffering": "no"}
    if request.run_id:
        headers["X-Medswin-Run"] = request.run_id
    return StreamingResponse(events, media_type="text/event-stream", headers=headers)


class RunCaller(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_id: str
    org_id: str


@router.get("/{pipeline}/chat/runs/{run_id}")
async def pipeline_chat_resume(pipeline: PipelineId, run_id: str, user_id: str, org_id: str, http_request: Request):
    user_id, org_id = bind_tenant(http_request, user_id, org_id)
    run = get_run(run_id)
    if not run or not run.owns(user_id, org_id) or run.pipeline != pipeline.value:
        raise HTTPException(status_code=404, detail="That answer is no longer available to resume.")
    from app.api.tenant import require_care_team

    await require_care_team(http_request, run.patient_id, org_id)
    return StreamingResponse(follow(run), media_type="text/event-stream", headers={"X-Accel-Buffering": "no"})


@router.post("/{pipeline}/chat/runs/{run_id}/cancel")
async def pipeline_chat_cancel(pipeline: PipelineId, run_id: str, request: RunCaller, http_request: Request):
    user_id, org_id = bind_tenant(http_request, request.user_id, request.org_id)
    run = get_run(run_id)
    if not run or run.pipeline != pipeline.value or not run.owns(user_id, org_id):
        raise HTTPException(status_code=404, detail="That answer is no longer available to resume.")
    from app.api.tenant import require_care_team

    await require_care_team(http_request, run.patient_id, org_id)
    if not cancel_run(run_id, user_id, org_id):
        raise HTTPException(status_code=404, detail="That answer is no longer available to resume.")
    return {"cancelled": True, "run_id": run_id}


def _failed_compare_arm(
    pipeline: PipelineId,
    exc: BaseException,
    *,
    trace_id: Optional[str] = None,
    medication_safety: Optional[Dict[str, Any]] = None,
    answer: str = _FAILED_TURN_TEXT,
    degraded: Optional[Dict[str, bool]] = None,
) -> ChatResponse:
    reason = f"{pipeline.value} pipeline failed: {type(exc).__name__}"
    decision = PolicyDecision(
        passed=False,
        action=PolicyAction.INSUFFICIENT_EVIDENCE,
        reason=reason,
    )
    return ChatResponse(
        answer=answer,
        answer_artifact=AnswerArtifact(content="", rendered_text=answer, abstained=True),
        evidence_bundle=EvidenceBundle(
            passages=[],
            total_tokens=0,
            cpg_count=0,
            emr_count=0,
            lit_count=0,
            safety_count=0,
            policy_decision=decision,
        ),
        safety_notes=type(exc).__name__,
        trace_id=trace_id or str(uuid4()),
        medication_safety=medication_safety,
        degraded_mode=degraded if degraded is not None else {"error": True},
        uncertainty_level="high",
        policy_decision=decision,
        pipeline=pipeline,
    )


async def _recorded_failed_compare_arm(pipeline: PipelineId, exc: BaseException, request: Any) -> ChatResponse:
    """A failed compare arm that still carries its medication alerts and a stored trace (API-01)."""
    trace_id, medication_safety, answer, degraded = await _record_failed_turn(pipeline, request, exc)
    return _failed_compare_arm(
        pipeline,
        exc,
        trace_id=trace_id,
        medication_safety=medication_safety,
        answer=answer,
        degraded=degraded,
    )


def _diff(left: ChatResponse, right: ChatResponse) -> Dict[str, Any]:
    left_docs = [row.doc_id for row in left.ranked_evidence]
    right_docs = [row.doc_id for row in right.ranked_evidence]
    return {
        "left_pipeline": left.pipeline.value,
        "right_pipeline": right.pipeline.value,
        "ranking_overlap": sorted(set(left_docs) & set(right_docs)),
        "left_only": sorted(set(left_docs) - set(right_docs)),
        "right_only": sorted(set(right_docs) - set(left_docs)),
        "left_abstained": bool(left.answer_artifact and left.answer_artifact.abstained),
        "right_abstained": bool(right.answer_artifact and right.answer_artifact.abstained),
        "latency_delta_ms": (right.timing_ms.get("total", 0.0) - left.timing_ms.get("total", 0.0)),
    }


async def _compare_arms(ordered: List[PipelineId], request: Any) -> Dict[str, ChatResponse]:
    """Run each requested pipeline in turn; one failed arm does not fail the comparison."""
    results: Dict[str, ChatResponse] = {}
    for pipeline in ordered:
        started = time.perf_counter()
        try:
            response = await _chat(pipeline, request)
        except HTTPException:
            raise
        except Exception as exc:  # noqa: BLE001
            logger.error("%s pipeline failed during compare: %s", pipeline.value, exc, exc_info=True)
            response = await _recorded_failed_compare_arm(pipeline, exc, request)
        response.timing_ms.setdefault("compare_wall", (time.perf_counter() - started) * 1000.0)
        results[pipeline.value] = response
    return results


@router.post("/compare", response_model=CompareResponse, responses=_BUSY)
async def pipeline_compare(request: CompareRequest, http_request: Request):
    request = await _bound_patient_chat(http_request, request)
    requested = list(dict.fromkeys(request.pipelines))
    if not requested:
        raise HTTPException(status_code=400, detail="At least one pipeline is required")
    # Each model run is a call against the caller's quota, so three pipelines cost three ticks (API-09).
    caller_quota.check(request.user_id, "compare", cost=len(requested))
    # Stable rotation makes long-lived compare clients fairer without changing
    # response ordering. The request still returns canonical pipeline keys.
    ordered = sorted(
        requested,
        key=lambda value: (sha256(f"{request.query}\0{value.value}".encode("utf-8")).hexdigest(), value.value),
    )
    async with chat_pool.slot("compare"):
        results = await _compare_arms(ordered, request)
    adjacent: Dict[str, Dict[str, Any]] = {}
    if PipelineId.NAIVE.value in results and PipelineId.TWO_STAGE.value in results:
        adjacent["naive_to_two_stage"] = _diff(results[PipelineId.NAIVE.value], results[PipelineId.TWO_STAGE.value])
    if PipelineId.TWO_STAGE.value in results and PipelineId.FULL.value in results:
        adjacent["two_stage_to_full"] = _diff(results[PipelineId.TWO_STAGE.value], results[PipelineId.FULL.value])
    return CompareResponse(query=redact_phi_text(request.query), results=results, adjacent_diffs=adjacent)


@router.get("/ready")
async def pipelines_ready():
    return {
        "contract_version": CONTRACT_VERSION,
        "pipelines": [item.value for item in PipelineId],
        "cloud_mode": settings.CLOUD_MODE,
        "embedding_model": settings.active_embedding_model(),
        "reranker_model": settings.active_reranker_model(),
        "generation_backend": settings.resolved_generation_backend(),
        "generation_model": settings.active_generation_model(),
        "system_eval_mode": settings.SYSTEM_EVAL_MODE,
    }


@router.get("/traces/{trace_id}")
async def pipeline_trace(trace_id: str, org_id: str, http_request: Request, include_details: bool = False):
    token_user = subject_identity(str(getattr(http_request.state, "user_id", "") or ""))
    org_id = bind_org(http_request, org_id)
    trace = await TraceRepository().get_by_id(trace_id, org_id)
    owner = subject_identity(str((trace or {}).get("user_id") or ""))
    if not trace or (token_user and owner != token_user):
        raise HTTPException(status_code=404, detail="Trace not found")
    return redacted_trace_summary(trace, include_policy_details=include_details)


@router.get("/traces/{trace_id}/audit-event")
async def pipeline_audit_event(trace_id: str, org_id: str, http_request: Request):
    """The trace as a FHIR AuditEvent: who, when, which model and release, what was decided."""
    token_user = subject_identity(str(getattr(http_request.state, "user_id", "") or ""))
    org_id = bind_org(http_request, org_id)
    trace = await TraceRepository().get_by_id(trace_id, org_id)
    owner = subject_identity(str((trace or {}).get("user_id") or ""))
    if not trace or (token_user and owner != token_user):
        raise HTTPException(status_code=404, detail="Trace not found")
    return audit_event(trace)


@router.get("/traces/{trace_id}/export")
async def pipeline_trace_export(trace_id: str, org_id: str, http_request: Request):
    """One trace as a self-contained, digest-stamped file for a reviewer (story S-record-3).

    Operators only: the file carries passage text, chart passages included, out of the system.
    """
    require_operator(http_request)
    org_id = bind_org(http_request, org_id)
    trace = await TraceRepository().get_by_id(trace_id, org_id)
    if not trace:
        raise HTTPException(status_code=404, detail="Trace not found")
    # The file carries the patient's chart passages, so it is a chart read like any other.
    from app.api.tenant import require_care_team

    await require_care_team(http_request, trace.get("patient_id"), org_id)
    exported_by = str(getattr(http_request.state, "user_id", "") or "local operator")
    chain_entry = None
    try:
        from app.core.database import get_database
        from app.medswin import trace_chain

        chain_entry = await get_database()[trace_chain.COLLECTION].find_one({"trace_id": trace_id, "org_id": org_id}, {"_id": 0})
    except Exception as exc:  # noqa: BLE001 - the export still serves; it says it has no chain entry
        logger.warning("Audit chain entry for trace export unavailable: %s", type(exc).__name__)
    bundle = export_trace(
        trace, exported_by=exported_by, chain_entry=chain_entry, signing_key=(settings.TRACE_EXPORT_SIGNING_KEY or "").strip() or None
    )
    return JSONResponse(
        bundle,
        headers={"Content-Disposition": f'attachment; filename="medswin-trace-{fhir_id(trace_id)}.json"'},
    )


@router.get("/sessions/{session_id}")
async def pipeline_session(session_id: str, org_id: str, http_request: Request):
    token_user = subject_identity(str(getattr(http_request.state, "user_id", "") or ""))
    org_id = bind_org(http_request, org_id)
    session = await SessionRepository().get_by_id(session_id, org_id)
    owner = subject_identity(str((session or {}).get("user_id") or ""))
    if not session or (token_user and owner != token_user):
        raise HTTPException(status_code=404, detail="Session not found")
    return {
        "session_id": session_id,
        "user_id": session.get("user_id"),
        "org_id": org_id,
        "created_at": str(session.get("created_at")),
        "last_active": str(session.get("last_active")),
        "metadata": redact_phi_payload(session.get("metadata") or {}),
    }


async def cleanup_pipeline_orchestrators() -> None:
    global _naive, _two_stage, _full
    for instance in (_naive, _two_stage, _full):
        if instance is not None:
            close = getattr(instance, "close", None)
            if close:
                await close()
    _naive = _two_stage = _full = None
