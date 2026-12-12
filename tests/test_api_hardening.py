"""API audit F-04, F-11, F-16, F-17, F-18."""

import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.auth import AuthMiddleware
from app.api.headers import NoStoreHeadersMiddleware
from app.api.v1.endpoints import storage
from app.core.config import settings


def _token(secret: str, claims: dict) -> str:
    # Local copy: importing tests.test_tenant_bind loads faiss before torch's first operation,
    # which crashes the claim verifier tests (three OpenMP runtimes; see audits.md N1).
    import base64
    import hashlib
    import hmac
    import json

    def b64(raw: bytes) -> str:
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

    head = b64(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    body = b64(json.dumps(claims).encode())
    sig = hmac.new(secret.encode(), f"{head}.{body}".encode(), hashlib.sha256).digest()
    return f"{head}.{body}.{b64(sig)}"

SECRET = "clinical-secret-value"
STATS = {
    "total_chunks": 3,
    "total_embeddings": 3,
    "index_exists": True,
    "index_manifest_path": "/srv/data/hnsw.manifest.json",
    "index_manifest": {"doc_ids": ["other-tenant-doc"]},
    "active_doc_ids": ["d1"],
}


class Storage:
    def __init__(self, rows=0):
        self.rows = rows
        self.reset = []

    async def get_storage_stats(self, org_id):
        return dict(STATS)

    async def list_chunks(self, skip, limit, filters):
        return [{"chunk_id": f"c{i}", "org_id": "org-a", "text": "t"} for i in range(min(self.rows, limit))]

    async def clear_benchmark_org(self, org_id, remove_indexes):
        self.reset.append(org_id)
        return {"org_id": org_id}


def _app(service):
    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.add_middleware(NoStoreHeadersMiddleware)
    app.include_router(storage.router, prefix="/api/v1/storage")
    app.dependency_overrides[storage.get_storage_service] = lambda: service
    return TestClient(app)


def _auth(monkeypatch, role):
    monkeypatch.setattr(settings, "ENABLE_AUTH", True)
    monkeypatch.setattr(settings, "ENABLE_RBAC", False)
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", SECRET)
    monkeypatch.setattr(settings, "AUTH_JWT_ALGORITHM", "HS256")
    token = _token(SECRET, {"sub": f"{role}-1", "org_id": "org-a", "role": role, "exp": int(time.time()) + 60})
    return {"Authorization": f"Bearer {token}"}


def test_benchmark_reset_runs_only_in_evaluation_mode(monkeypatch):
    service = Storage()
    client = _app(service)
    monkeypatch.setattr(settings, "SYSTEM_EVAL_MODE", False)
    assert client.post("/api/v1/storage/benchmark/reset", json={"org_id": "org-a"}).status_code == 404
    monkeypatch.setattr(settings, "SYSTEM_EVAL_MODE", True)
    assert client.post("/api/v1/storage/benchmark/reset", json={"org_id": "org-a"}).status_code == 200
    assert service.reset == ["org-a"]


def test_a_clinician_does_not_see_the_shared_index_manifest(monkeypatch):
    client = _app(Storage())
    seen = client.get("/api/v1/storage/stats", params={"org_id": "org-a"}, headers=_auth(monkeypatch, "clinician")).json()
    assert "other-tenant-doc" not in str(seen) and "/srv/data" not in str(seen)
    assert seen["total_chunks"] == 3
    ops = client.get("/api/v1/storage/stats", params={"org_id": "org-a"}, headers=_auth(monkeypatch, "operator")).json()
    assert ops["index_manifest"] == {"doc_ids": ["other-tenant-doc"]}


def test_chunk_paging_is_bounded_and_says_when_more_exist():
    client = _app(Storage(rows=3))
    assert client.get("/api/v1/storage/chunks", params={"org_id": "org-a", "limit": 5000}).status_code == 422
    page = client.get("/api/v1/storage/chunks", params={"org_id": "org-a", "limit": 2}).json()
    assert page["count"] == 2 and page["has_more"] is True
    last = client.get("/api/v1/storage/chunks", params={"org_id": "org-a", "limit": 5}).json()
    assert last["count"] == 3 and last["has_more"] is False


def test_api_responses_are_not_cached_or_sniffed():
    resp = _app(Storage()).get("/api/v1/storage/stats", params={"org_id": "org-a"})
    assert resp.headers["cache-control"] == "no-store"
    assert resp.headers["x-content-type-options"] == "nosniff"


def test_a_401_names_the_bearer_scheme(monkeypatch):
    _auth(monkeypatch, "clinician")
    resp = _app(Storage()).get("/api/v1/storage/stats", params={"org_id": "org-a"})
    assert resp.status_code == 401
    assert resp.headers["www-authenticate"] == "Bearer"


def test_auth_on_needs_a_strong_secret_an_issuer_and_an_audience(monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_AUTH", True)
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", "password123")
    monkeypatch.setattr(settings, "AUTH_JWT_AUDIENCE", None)
    monkeypatch.setattr(settings, "AUTH_JWT_ISSUER", None)
    with pytest.raises(ValueError, match="AUTH_JWT_AUDIENCE"):
        settings.enforce_auth_settings()
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", "x" * 40)
    monkeypatch.setattr(settings, "AUTH_JWT_AUDIENCE", "medswin")
    monkeypatch.setattr(settings, "AUTH_JWT_ISSUER", "https://idp.example")
    settings.enforce_auth_settings()
    monkeypatch.setattr(settings, "ENABLE_AUTH", False)
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", None)
    settings.enforce_auth_settings()


def test_a_replayed_cds_feedback_is_stored_and_counted_once(monkeypatch):
    """F-09: an EHR retry added a row and counted another override."""
    from app.api import cds
    from app.core import telemetry

    stored = {}

    async def record(service_id, documents):
        new = []
        for document in documents:
            key = (document["org_id"], document["feedback_key"])
            new.append(key not in stored)
            stored.setdefault(key, document)
        return new

    async def lookup(card_id):
        return {"user_id": "clinician-1", "org_id": "org-a"}

    counted = []
    monkeypatch.setattr(telemetry, "record_feedback", lambda outcome, code: counted.append(outcome))
    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(cds.router)
    app.dependency_overrides[cds.get_feedback_recorder] = lambda: record
    app.dependency_overrides[cds.get_card_lookup] = lambda: lookup
    client = TestClient(app)
    headers = _auth(monkeypatch, "clinician")
    item = {"card": "trace-1", "outcome": "overridden", "outcomeTimestamp": "2026-12-12T01:00:00Z"}
    body = {"feedback": [item, item]}
    for _ in range(2):
        assert client.post("/cds-services/medswin-evidence/feedback", json=body, headers=headers).status_code == 200
    assert len(stored) == 1 and counted == ["overridden"]
    later = {**item, "outcomeTimestamp": "2026-12-12T02:00:00Z"}
    client.post("/cds-services/medswin-evidence/feedback", json={"feedback": [later]}, headers=headers)
    assert len(stored) == 2
    too_many = {"feedback": [item] * 101}
    assert client.post("/cds-services/medswin-evidence/feedback", json=too_many, headers=headers).status_code == 422


def test_retrieval_search_gives_chart_passages_to_operators_only(monkeypatch):
    """F-10: storage routes hid chart text from clinicians but retrieval search returned it."""
    from app.api.v1.endpoints import retrieval

    seen = []

    async def _search(request):
        seen.append(request.patient_id)
        return retrieval.RetrievalResponse(query="q", org_id="org-a", documents=[], total_documents=0, retrieval_time=0.0, used_reranking=False)

    monkeypatch.setattr(retrieval, "_search", _search)
    app = FastAPI()
    app.add_middleware(AuthMiddleware)
    app.include_router(retrieval.router, prefix="/api/v1/retrieval")
    client = TestClient(app)
    clinician = _auth(monkeypatch, "clinician")
    chart = {"query": "creatinine", "org_id": "org-a", "patient_id": "pt-1", "source_type": "EMR"}
    assert client.post("/api/v1/retrieval/search", json=chart, headers=clinician).status_code == 403
    general = {"query": "metformin", "org_id": "org-a", "patient_id": "pt-1"}
    assert client.post("/api/v1/retrieval/search", json=general, headers=clinician).status_code == 200
    assert seen == [None]
    operator = _auth(monkeypatch, "operator")
    assert client.post("/api/v1/retrieval/search", json=chart, headers=operator).status_code == 200
    assert seen == [None, "pt-1"]
