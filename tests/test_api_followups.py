"""API audit follow-ups: cancel and retention on runs, care-team identity, model paths, compare quota."""

import asyncio
import time
from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.api import chat_runs
from app.api.admission import caller_quota
from app.api.v1.endpoints import dashboard, pipelines
from app.core.config import settings
from app.main import app
from tests.test_auth import _token


@pytest.fixture
def auth_on(monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_AUTH", True)
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", "followup-secret-value")
    monkeypatch.setattr(settings, "AUTH_JWT_ALGORITHM", "HS256")
    monkeypatch.setattr(settings, "AUTH_JWT_AUDIENCE", None)
    monkeypatch.setattr(settings, "AUTH_JWT_ISSUER", None)


def _headers(sub="dr-chen", role="clinician"):
    token = _token(
        "followup-secret-value",
        {"sub": sub, "org_id": "clinic-1", "role": role, "exp": int(time.time()) + 60},
    )
    return {"Authorization": f"Bearer {token}"}


@pytest.fixture(autouse=True)
def _clean_state():
    chat_runs._runs.clear()
    caller_quota.reset()
    yield
    chat_runs._runs.clear()
    caller_quota.reset()


# API-04: cancelling a run applies the same care-team check as reading it.
def test_cancel_refuses_a_caller_no_longer_on_the_care_team(auth_on, monkeypatch):
    member = [True]

    async def allow(org_id, user_id, patient_id):
        return member[0]

    monkeypatch.setattr("app.api.tenant.care_team_allows", allow)
    run = chat_runs.start_run("run-cancel-1", "dr-chen", "clinic-1", "full", "pt-1")
    url = "/api/v1/pipelines/full/chat/runs/run-cancel-1/cancel"
    body = {"user_id": "dr-chen", "org_id": "clinic-1"}

    member[0] = False
    refused = TestClient(app).post(url, json=body, headers=_headers())
    assert refused.status_code == 403
    assert run.cancelled is False

    member[0] = True
    allowed = TestClient(app).post(url, json=body, headers=_headers())
    assert allowed.status_code == 200
    assert run.cancelled is True


# API-05: a finished run past retention cannot be read, so it cannot be resumed.
def test_an_expired_finished_run_is_not_returned(monkeypatch):
    clock = [5000.0]
    monkeypatch.setattr(chat_runs.time, "monotonic", lambda: clock[0])
    run = chat_runs.start_run("run-expired", "u", "o", "full")
    run.finish()

    clock[0] += chat_runs.RETENTION_S - 1
    assert chat_runs.get_run("run-expired") is run

    clock[0] += 2
    assert chat_runs.get_run("run-expired") is None


def test_an_expired_finished_run_cannot_be_resumed_over_http(auth_on, monkeypatch):
    async def allow(org_id, user_id, patient_id):
        return True

    monkeypatch.setattr("app.api.tenant.care_team_allows", allow)
    clock = [5000.0]
    monkeypatch.setattr(chat_runs.time, "monotonic", lambda: clock[0])
    run = chat_runs.start_run("run-expired-http", "dr-chen", "clinic-1", "full", "pt-1")
    run.append('event: final\ndata: {"answer": "old"}\n\n')
    run.finish()
    clock[0] += chat_runs.RETENTION_S + 60

    url = "/api/v1/pipelines/full/chat/runs/run-expired-http"
    resp = TestClient(app).get(url, params={"user_id": "dr-chen", "org_id": "clinic-1"}, headers=_headers())
    assert resp.status_code == 404
    assert "old" not in resp.text


# API-07: the care-team check uses the same subject identity that ownership uses.
def _request(sub):
    return SimpleNamespace(state=SimpleNamespace(user_id=sub, roles=[], org_id="clinic-1"))


def test_a_practitioner_prefixed_subject_matches_a_bare_care_team_row(auth_on, monkeypatch):
    from app.api.tenant import require_care_team

    stored_rows = {("clinic-1", "dr-1", "pt-1")}

    async def is_member(org_id, user_id, patient_id):
        return (org_id, user_id, patient_id) in stored_rows

    monkeypatch.setattr("app.api.tenant.care_team_allows", is_member)
    asyncio.run(require_care_team(_request("Practitioner/dr-1"), "pt-1", "clinic-1"))


def test_a_patient_subject_does_not_match_a_bare_care_team_row(auth_on, monkeypatch):
    from app.api.tenant import require_care_team

    stored_rows = {("clinic-1", "dr-1", "pt-1")}

    async def is_member(org_id, user_id, patient_id):
        return (org_id, user_id, patient_id) in stored_rows

    monkeypatch.setattr("app.api.tenant.care_team_allows", is_member)
    with pytest.raises(HTTPException) as refused:
        asyncio.run(require_care_team(_request("Patient/dr-1"), "pt-1", "clinic-1"))
    assert refused.value.status_code == 403


@pytest.mark.parametrize("path", ["stats", "dataset/pubmedqa", "status", "models"])
def test_dashboard_reads_need_the_operator_role(auth_on, path):
    resp = TestClient(app).get(f"/api/v1/dashboard/{path}", headers=_headers())

    assert resp.status_code == 403


# API-08: /models names the models but does not return server filesystem paths.
def test_models_listing_does_not_return_server_paths(auth_on):
    class Stub:
        async def get_all_models_info(self):
            return {
                "embedder": {
                    "name": "embedder",
                    "repo_id": "org/embedder",
                    "local_path": "/srv/medswin/models/embedder",
                    "exists": True,
                }
            }

    app.dependency_overrides[dashboard.get_model_service] = lambda: Stub()
    try:
        resp = TestClient(app).get("/api/v1/dashboard/models", headers=_headers(role="operator"))
    finally:
        app.dependency_overrides.pop(dashboard.get_model_service, None)
    assert resp.status_code == 200
    model = resp.json()["models"]["embedder"]
    assert model["name"] == "embedder"
    assert model["exists"] is True
    assert "local_path" not in model
    assert "/srv/medswin" not in resp.text


# API-09: a comparison charges one quota tick for each model run it makes.
def test_one_compare_of_three_pipelines_uses_three_quota_ticks(monkeypatch):
    monkeypatch.setattr(settings, "CHAT_PER_CALLER_PER_MINUTE", 3)
    monkeypatch.setattr(settings, "CHAT_MAX_CONCURRENCY", 8)

    async def fake_chat(pipeline, request):
        return pipelines._failed_compare_arm(pipeline, RuntimeError("stub"))

    monkeypatch.setattr(pipelines, "_chat", fake_chat)
    client = TestClient(app)
    body = {"query": "Is metformin first-line?", "user_id": "quota-user", "org_id": "o"}
    compare = dict(body, pipelines=["naive", "two-stage", "full"])

    assert client.post("/api/v1/pipelines/compare", json=compare).status_code == 200
    blocked = client.post("/api/v1/pipelines/two-stage/chat", json=body)
    assert blocked.status_code == 429
    assert blocked.headers["retry-after"]


def test_a_compare_larger_than_the_quota_is_refused_before_any_model_runs(monkeypatch):
    monkeypatch.setattr(settings, "CHAT_PER_CALLER_PER_MINUTE", 2)
    monkeypatch.setattr(settings, "CHAT_MAX_CONCURRENCY", 8)
    called = []

    async def fake_chat(pipeline, request):
        called.append(pipeline)
        return pipelines._failed_compare_arm(pipeline, RuntimeError("stub"))

    monkeypatch.setattr(pipelines, "_chat", fake_chat)
    body = {
        "query": "Is metformin first-line?",
        "user_id": "quota-user",
        "org_id": "o",
        "pipelines": ["naive", "two-stage", "full"],
    }
    resp = TestClient(app).post("/api/v1/pipelines/compare", json=body)
    assert resp.status_code == 429
    assert called == []


# API-11: every route the app serves is named in docs/API.md (path parameters compared by shape only).
def test_every_served_api_route_is_named_in_the_api_doc():
    import re
    from pathlib import Path

    from fastapi.routing import APIRoute

    def shape(path: str) -> str:
        return re.sub(r"\{[^}]*\}", "{}", path)

    doc = shape((Path(__file__).resolve().parents[1] / "docs" / "API.md").read_text(encoding="utf-8"))
    missing = sorted(
        {
            f"{method} {route.path}"
            for route in app.routes
            if isinstance(route, APIRoute) and route.include_in_schema and route.path.startswith(("/api/v1/", "/cds-services"))
            for method in route.methods
            if shape(route.path) not in doc
        }
    )
    assert missing == []
