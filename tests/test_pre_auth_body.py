"""API-13: an unauthenticated chunked body is not buffered; an authenticated one keeps the size limit."""

import asyncio
import time

from app.api import auth as auth_module
from app.api import revocation
from app.core.config import settings
from app.main import app
from tests.test_tenant_bind import _token

CHUNK = 64 * 1024
TOTAL_CHUNKS = 800  # about 50 MB in total, sent without Content-Length


def _scope(path, token=None):
    headers = [(b"content-type", b"multipart/form-data; boundary=x"), (b"host", b"testserver")]
    if token:
        headers.append((b"authorization", f"Bearer {token}".encode()))
    return {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
        "scheme": "http", "path": path, "raw_path": path.encode(), "root_path": "", "query_string": b"",
        "headers": headers, "client": ("203.0.113.9", 50000), "server": ("testserver", 80),
    }


def _drive(path, token=None):
    delivered = {"bytes": 0, "sent": 0}
    sent = []

    async def receive():
        if delivered["sent"] >= TOTAL_CHUNKS:
            return {"type": "http.request", "body": b"", "more_body": False}
        delivered["sent"] += 1
        delivered["bytes"] += CHUNK
        return {"type": "http.request", "body": b"x" * CHUNK, "more_body": True}

    async def send(message):
        sent.append(message)

    asyncio.run(app(_scope(path, token), receive, send))
    status = next((m["status"] for m in sent if m["type"] == "http.response.start"), None)
    return status, delivered["bytes"]


def test_an_unauthenticated_chunked_upload_is_refused_before_its_body_is_read(monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_AUTH", True)
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", "clinical-secret-value")
    status, read = _drive("/api/v1/preprocessing/upload-and-chunk")
    assert status == 401
    assert read <= CHUNK


def test_an_authenticated_chunked_body_over_the_route_limit_is_still_refused(monkeypatch):
    secret = "clinical-secret-value"
    monkeypatch.setattr(settings, "ENABLE_AUTH", True)
    monkeypatch.setattr(settings, "ENABLE_RBAC", False)
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", secret)
    monkeypatch.setattr(settings, "AUTH_JWT_ALGORITHM", "HS256")
    monkeypatch.setattr(settings, "AUTH_JWT_AUDIENCE", None)
    monkeypatch.setattr(settings, "AUTH_JWT_ISSUER", None)
    monkeypatch.setattr(settings, "MAX_REQUEST_BYTES", 1024 * 1024)
    monkeypatch.setattr(revocation, "is_loaded", lambda: True)
    monkeypatch.setattr(auth_module, "is_revoked", lambda claims: False)
    token = _token(secret, {"sub": "dr-1", "org_id": "org-a", "exp": int(time.time()) + 60})
    status, _read = _drive("/api/v1/preprocessing/chunk", token=token)
    assert status == 413
