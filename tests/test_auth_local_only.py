from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api.auth import AuthMiddleware
from app.core.config import settings


def _app():
    app = FastAPI()
    app.add_middleware(AuthMiddleware)

    @app.get("/api/v1/thing")
    def thing():
        return {"ok": True}

    return app


def test_auth_off_admits_only_this_machine(monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_AUTH", False)
    monkeypatch.setattr(settings, "ENABLE_RBAC", False)
    local = TestClient(_app(), client=("127.0.0.1", 50000))
    remote = TestClient(_app(), client=("192.168.1.20", 50000))
    assert local.get("/api/v1/thing").status_code == 200
    response = remote.get("/api/v1/thing")
    assert response.status_code == 403
    assert "only this machine" in response.json()["detail"]
