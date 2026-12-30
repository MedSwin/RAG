"""API-01 and API-02: a failed chat or compare arm still returns medication_safety and writes a trace."""

import asyncio
import json
import types

from fastapi.responses import JSONResponse

from app.api.v1.endpoints import pipelines
from app.schemas.enums import PipelineId

QUERY = "Can I start sumatriptan in a patient taking phenelzine?"


class _Traces:
    def __init__(self):
        self.created = []

    async def create(self, trace, org_id):
        self.created.append((trace, org_id))
        return {"trace_id": trace.trace_id}


def _request(query=QUERY):
    return pipelines.PipelineChatRequest(query=query, user_id="dr-1", org_id="org-a")


def test_a_failed_compare_arm_carries_medication_safety_and_a_stored_trace(monkeypatch):
    traces = _Traces()
    monkeypatch.setattr(pipelines, "TraceRepository", lambda: traces)

    async def boom(pipeline, request):
        raise RuntimeError("model gateway down")

    monkeypatch.setattr(pipelines, "_chat", boom)
    results = asyncio.run(pipelines._compare_arms([PipelineId.NAIVE], _request()))

    arm = results["naive"]
    assert arm.medication_safety is not None
    assert any(alert["rule_id"] for alert in arm.medication_safety.get("alerts", []))
    assert len(traces.created) == 1
    stored, org_id = traces.created[0]
    assert org_id == "org-a"
    assert stored.trace_id == arm.trace_id
    assert stored.error_type == "RuntimeError"


def test_a_failed_chat_returns_500_with_medication_safety_and_writes_a_trace(monkeypatch):
    traces = _Traces()
    monkeypatch.setattr(pipelines, "TraceRepository", lambda: traces)
    monkeypatch.setattr(pipelines.caller_quota, "check", lambda *_args, **_kwargs: None)

    async def bound(http_request, request):
        return request

    async def boom(pipeline, request):
        raise RuntimeError("uncaught in the orchestrator")

    monkeypatch.setattr(pipelines, "_bound_patient_chat", bound)
    monkeypatch.setattr(pipelines, "_chat", boom)
    http_request = types.SimpleNamespace(state=types.SimpleNamespace(), headers={}, url=types.SimpleNamespace(path="/x"))

    response = asyncio.run(pipelines.pipeline_chat(PipelineId.TWO_STAGE, _request(), http_request))

    assert isinstance(response, JSONResponse)
    assert response.status_code == 500
    body = json.loads(response.body)
    assert body["medication_safety"]["alerts"]
    assert body["trace_id"] == traces.created[0][0].trace_id
    assert len(traces.created) == 1
