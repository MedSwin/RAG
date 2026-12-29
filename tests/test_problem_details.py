"""Story S-api-5: every error is RFC 9457 problem JSON with a request ID (API audit F-13)."""

from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app


def _is_problem(resp, status):
    assert resp.status_code == status
    assert resp.headers["content-type"].startswith("application/problem+json")
    body = resp.json()
    assert body["status"] == status and body["type"] == "about:blank" and body["title"]
    assert isinstance(body["detail"], str) and body["detail"]
    assert body["request_id"] == resp.headers["x-request-id"]
    return body


def test_validation_404_413_and_auth_errors_share_one_format(monkeypatch):
    client = TestClient(app)
    body = _is_problem(client.post("/api/v1/pipelines/naive/chat", json={"query": ""}), 422)
    assert body["detail"].startswith("The request was not valid")
    assert {"type", "loc", "msg"} == set(body["errors"][0])

    _is_problem(client.get("/api/v1/no-such-route"), 404)

    monkeypatch.setattr(settings, "MAX_REQUEST_BYTES", 100)
    big = b'{"query": "' + b"a" * 500 + b'"}'
    _is_problem(client.post("/api/v1/pipelines/naive/chat", content=big, headers={"content-type": "application/json"}), 413)
    monkeypatch.undo()

    monkeypatch.setattr(settings, "ENABLE_AUTH", True)
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", "x" * 40)
    resp = client.post("/api/v1/pipelines/naive/chat", json={"query": "q"})
    _is_problem(resp, 401)
    assert resp.headers["www-authenticate"] == "Bearer"


def test_a_caller_request_id_is_kept_and_a_bad_one_replaced():
    client = TestClient(app)
    kept = client.get("/api/v1/no-such-route", headers={"x-request-id": "clinic-42.a"})
    assert kept.headers["x-request-id"] == "clinic-42.a" and kept.json()["request_id"] == "clinic-42.a"
    replaced = client.get("/api/v1/no-such-route", headers={"x-request-id": "bad id\n"})
    assert replaced.headers["x-request-id"] != "bad id\n" and len(replaced.headers["x-request-id"]) == 32


def test_an_unhandled_error_is_a_problem_without_internals():
    from fastapi import FastAPI

    from app.api.errors import RequestIdMiddleware, unhandled_exception_handler

    small = FastAPI()
    small.add_exception_handler(Exception, unhandled_exception_handler)
    small.add_middleware(RequestIdMiddleware)

    @small.get("/boom")
    async def boom():
        raise KeyError("patient 555-234-5678")

    resp = TestClient(small, raise_server_exceptions=False).get("/boom")
    assert resp.status_code == 500 and resp.json()["detail"] == "Internal server error"
    assert "555" not in resp.text and "KeyError" not in resp.text


def test_wrong_status_codes_from_the_audit_are_fixed(monkeypatch):
    client = TestClient(app)
    long_get = client.get("/api/v1/retrieval/search", params={"query": "a" * 7000, "org_id": "o"})
    assert long_get.status_code == 422

    from app.api.v1.endpoints import dashboard

    class Unknown:
        async def get_dataset_info(self, name):
            raise ValueError(f"Unknown dataset: {name}")

    app.dependency_overrides[dashboard.get_hf_service] = lambda: Unknown()
    try:
        _is_problem(client.get("/api/v1/dashboard/dataset/nope"), 404)
    finally:
        app.dependency_overrides.clear()


def test_the_spec_is_public_and_documents_problem_errors(monkeypatch):
    """F-15: /openapi.json was 401 with auth on, so /docs could not load; errors were undocumented."""
    monkeypatch.setattr(settings, "ENABLE_AUTH", True)
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", "x" * 40)
    resp = TestClient(app).get("/openapi.json")
    assert resp.status_code == 200
    spec = resp.json()
    chat = spec["paths"]["/api/v1/pipelines/{pipeline}/chat"]["post"]["responses"]
    for code in ("401", "403", "413", "422", "500"):
        assert list(chat[code]["content"]) == ["application/problem+json"]
    assert "Retry-After" in spec["paths"]["/api/v1/differential"]["post"]["responses"]["429"]["headers"]
    assert spec["components"]["securitySchemes"]["bearerAuth"]["scheme"] == "bearer"


def test_openapi_documents_quota_429_on_search_and_embedding_and_lists_metrics():
    from app.main import app

    app.openapi_schema = None
    spec = app.openapi()
    for path, method in (
        ("/api/v1/retrieval/search", "post"),
        ("/api/v1/retrieval/search", "get"),
        ("/api/v1/embedding/embed", "post"),
        ("/api/v1/embedding/embed/batch", "post"),
    ):
        responses = spec["paths"][path][method]["responses"]
        assert "429" in responses, path
        assert "Retry-After" in responses["429"]["headers"], path
    assert "/metrics" in spec["paths"]
    assert "get" in spec["paths"]["/api/v1/pipelines/{pipeline}/chat/runs/{run_id}"]
    assert "post" in spec["paths"]["/api/v1/pipelines/{pipeline}/chat/runs/{run_id}/cancel"]
