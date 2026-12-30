"""Operator chart access needs a recorded reason; cloud embedding and preprocessing are operator tools."""

import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.admission import caller_quota
from app.api.v1.endpoints import embedding, pipelines, preprocessing, retrieval, storage
from app.api.auth import AuthMiddleware
from app.core.config import settings
from app.schemas.enums import SourceType
from tests.test_auth import _token

SECRET = "access-rules-secret-value"
REASON = {"X-Access-Reason": "Incident 12: checking a failed chart import"}


@pytest.fixture(autouse=True)
def _auth_on(monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_AUTH", True)
    monkeypatch.setattr(settings, "ENABLE_RBAC", False)
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", SECRET)
    monkeypatch.setattr(settings, "AUTH_JWT_ALGORITHM", "HS256")
    monkeypatch.setattr(settings, "AUTH_JWT_AUDIENCE", None)
    monkeypatch.setattr(settings, "AUTH_JWT_ISSUER", None)
    caller_quota.reset()


def _headers(role, extra=None):
    token = _token(SECRET, {"sub": f"{role}-1", "org_id": "org-a", "role": role, "exp": int(time.time()) + 60})
    return {"Authorization": f"Bearer {token}", **(extra or {})}


@pytest.fixture
def members(monkeypatch):
    """The care team lists nobody unless a test adds a (user, patient) pair."""
    pairs: set = set()

    async def allows(org_id, user_id, patient_id):
        return (user_id, patient_id) in pairs

    monkeypatch.setattr("app.api.tenant.care_team_allows", allows)
    return pairs


@pytest.fixture
def records(monkeypatch):
    saved: list = []

    async def record(entry):
        saved.append(entry)

    monkeypatch.setattr("app.api.tenant.record_access_override", record)
    return saved


def _client(router, prefix, overrides=None):
    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(router, prefix=prefix)
    app.dependency_overrides.update(overrides or {})
    return TestClient(app)


@pytest.fixture
def search(monkeypatch):
    async def _search(request):
        return retrieval.RetrievalResponse(
            query="q", org_id="org-a", documents=[], total_documents=0, retrieval_time=0.0, used_reranking=False
        )

    monkeypatch.setattr(retrieval, "_search", _search)
    return _client(retrieval.router, "/api/v1/retrieval")


CHART = {"query": "creatinine", "org_id": "org-a", "patient_id": "pt-1", "source_type": "EMR"}


def test_an_operator_outside_the_care_team_must_give_a_reason(search, members, records):
    refused = search.post("/api/v1/retrieval/search", json=CHART, headers=_headers("operator"))
    assert refused.status_code == 403 and "X-Access-Reason" in refused.json()["detail"]
    short = search.post("/api/v1/retrieval/search", json=CHART, headers=_headers("operator", {"X-Access-Reason": "look"}))
    assert short.status_code == 403
    assert records == []


def test_a_given_reason_is_recorded_before_the_chart_is_read(search, members, records):
    ok = search.post("/api/v1/retrieval/search", json=CHART, headers=_headers("operator", REASON))
    assert ok.status_code == 200
    assert len(records) == 1
    entry = records[0]
    assert (entry["org_id"], entry["user_id"], entry["patient_id"]) == ("org-a", "operator-1", "pt-1")
    assert entry["reason"] == REASON["X-Access-Reason"]
    assert entry["path"] == "/api/v1/retrieval/search" and entry["method"] == "POST" and entry["at"]


def test_the_chart_stays_closed_when_the_reason_cannot_be_recorded(search, members, monkeypatch):
    async def fail(entry):
        raise RuntimeError("database down")

    monkeypatch.setattr("app.api.tenant.record_access_override", fail)
    resp = search.post("/api/v1/retrieval/search", json=CHART, headers=_headers("operator", REASON))
    assert resp.status_code == 503


def test_an_operator_on_the_care_team_needs_no_reason(search, members, records):
    members.add(("operator-1", "pt-1"))
    assert search.post("/api/v1/retrieval/search", json=CHART, headers=_headers("operator")).status_code == 200
    assert records == []


class _Chunks:
    rows = [
        {"chunk_id": "c-lit", "text": "Guidance text.", "source_type": "LIT", "org_id": "org-a"},
        {"chunk_id": "c-emr", "text": "Creatinine 120.", "source_type": "EMR", "org_id": "org-a", "patient_id": "pt-1"},
        {"chunk_id": "c-orphan", "text": "Sodium 130.", "source_type": "EMR", "org_id": "org-a"},
    ]

    async def get_chunk(self, chunk_id, org_id=None):
        return next((dict(r) for r in self.rows if r["chunk_id"] == chunk_id), None)

    async def list_chunks(self, skip=0, limit=100, filters=None):
        excluded = ((filters or {}).get("source_type") or {}).get("$ne")
        return [dict(r) for r in self.rows if r["source_type"] != excluded]


@pytest.fixture
def chunks():
    return _client(storage.router, "/api/v1/storage", {storage.get_storage_service: lambda: _Chunks()})


def test_an_operator_reading_one_chart_chunk_must_give_a_reason(chunks, members, records):
    url = "/api/v1/storage/chunks/c-emr"
    assert chunks.get(url, params={"org_id": "org-a"}, headers=_headers("operator")).status_code == 403
    assert chunks.get(url, params={"org_id": "org-a"}, headers=_headers("operator", REASON)).status_code == 200
    assert [r["patient_id"] for r in records] == ["pt-1"]


def test_listing_chunks_shows_an_operator_chart_rows_only_with_a_reason(chunks, members, records):
    plain = chunks.get("/api/v1/storage/chunks", params={"org_id": "org-a"}, headers=_headers("operator")).json()
    assert [c["chunk_id"] for c in plain["chunks"]] == ["c-lit"]
    assert records == []
    full = chunks.get("/api/v1/storage/chunks", params={"org_id": "org-a"}, headers=_headers("operator", REASON)).json()
    assert [c["chunk_id"] for c in full["chunks"]] == ["c-lit", "c-emr", "c-orphan"]
    assert [r["patient_id"] for r in records] == ["*"]


def test_a_chart_chunk_with_no_patient_still_needs_a_reason(chunks, members, records):
    url = "/api/v1/storage/chunks/c-orphan"
    assert chunks.get(url, params={"org_id": "org-a"}, headers=_headers("operator")).status_code == 403
    assert chunks.get(url, params={"org_id": "org-a"}, headers=_headers("operator", REASON)).status_code == 200
    assert [r["patient_id"] for r in records] == ["*"]


def test_exporting_a_patient_trace_needs_the_care_team_or_a_reason(members, records, monkeypatch):
    class Traces:
        async def get_by_id(self, trace_id, org_id):
            return {"trace_id": trace_id, "org_id": org_id, "user_id": "dr-1", "patient_id": "pt-9", "query": "creatinine"}

    monkeypatch.setattr(pipelines, "TraceRepository", Traces)
    monkeypatch.setattr(pipelines, "export_trace", lambda trace, **kwargs: {"trace_id": trace["trace_id"]})
    client = _client(pipelines.router, "/api/v1/pipelines")
    url = "/api/v1/pipelines/traces/t-1/export"
    refused = client.get(url, params={"org_id": "org-a"}, headers=_headers("operator"))
    assert refused.status_code == 403 and "X-Access-Reason" in refused.json()["detail"]
    assert client.get(url, params={"org_id": "org-a"}, headers=_headers("operator", REASON)).status_code == 200
    assert [r["patient_id"] for r in records] == ["pt-9"]


ROUTES = [
    (embedding.router, "/api/v1/embedding", "/embed", {"json": {"text": "cough"}}),
    (embedding.router, "/api/v1/embedding", "/embed/batch", {"json": {"texts": ["cough"]}}),
    (preprocessing.router, "/api/v1/preprocessing", "/chunk", {"json": {"data": []}}),
    (preprocessing.router, "/api/v1/preprocessing", "/validate-chunks", {"json": []}),
    (preprocessing.router, "/api/v1/preprocessing", "/upload-and-chunk", {"files": {"file": ("a.json", b"[]")}}),
]


@pytest.mark.parametrize("router,prefix,path,body", ROUTES)
def test_in_cloud_mode_these_routes_are_operator_only(monkeypatch, router, prefix, path, body):
    monkeypatch.setattr(settings, "CLOUD_MODE", True)
    client = _client(router, prefix)
    assert client.post(prefix + path, headers=_headers("clinician"), **body).status_code == 403


@pytest.mark.parametrize("router,prefix,path,body", ROUTES)
def test_outside_cloud_mode_a_clinician_is_not_refused(monkeypatch, router, prefix, path, body):
    monkeypatch.setattr(settings, "CLOUD_MODE", False)

    async def no_model(*_args, **_kwargs):
        raise RuntimeError("no model in this test")

    monkeypatch.setattr(embedding.asyncio, "to_thread", no_model)
    client = _client(router, prefix)
    assert client.post(prefix + path, headers=_headers("clinician"), **body).status_code != 403
