"""API audit F-05, F-06, F-07: bounded request bodies and validation errors without the input."""

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.testclient import TestClient
from pydantic import BaseModel, Field

from app.api.limits import BodySizeLimitMiddleware, validation_error_handler
from app.core.config import settings


class Ask(BaseModel):
    query: str = Field(max_length=50)


def _app():
    app = FastAPI()
    app.add_middleware(BodySizeLimitMiddleware)
    app.add_exception_handler(RequestValidationError, validation_error_handler)

    @app.post("/ask")
    async def ask(body: Ask):
        return {"ok": True, "n": len(body.query)}

    return app


def test_a_body_over_the_limit_is_refused_with_413(monkeypatch):
    monkeypatch.setattr(settings, "MAX_REQUEST_BYTES", 1000)
    client = TestClient(_app())
    big = '{"query": "' + "x" * 5000 + '"}'
    resp = client.post("/ask", content=big, headers={"content-type": "application/json"})
    assert resp.status_code == 413
    assert len(resp.content) < 200


def test_a_chunked_body_over_the_limit_is_refused(monkeypatch):
    monkeypatch.setattr(settings, "MAX_REQUEST_BYTES", 1000)
    client = TestClient(_app())

    def chunks():
        yield b'{"query": "'
        for _ in range(20):
            yield b"x" * 100
        yield b'"}'

    resp = client.post("/ask", content=chunks(), headers={"content-type": "application/json"})
    assert resp.status_code == 413


def test_a_small_body_still_reaches_the_route(monkeypatch):
    monkeypatch.setattr(settings, "MAX_REQUEST_BYTES", 1000)
    client = TestClient(_app())
    assert client.post("/ask", json={"query": "Is metformin safe?"}).json() == {"ok": True, "n": 18}

    def chunks():
        yield b'{"query": '
        yield b'"short"}'

    resp = client.post("/ask", content=chunks(), headers={"content-type": "application/json"})
    assert resp.json() == {"ok": True, "n": 5}


def test_a_validation_error_does_not_repeat_the_input():
    client = TestClient(_app())
    phi = "Patient John Citizen DOB 01/02/1960 MRN 1234567 phone 0412 345 678 asks about warfarin"
    resp = client.post("/ask", json={"query": phi})
    assert resp.status_code == 422
    assert "John Citizen" not in resp.text and "0412" not in resp.text
    assert resp.json()["errors"][0]["loc"] == ["body", "query"]


def test_the_cds_clinical_question_has_the_same_limit():
    """F-06: context.clinicalQuestion bypassed the 6,000-character limit of context.question."""
    from app.api.cds import get_cds_chat, router

    called = []

    async def chat(**kwargs):
        called.append(kwargs)
        raise AssertionError("chat must not run for an over-long question")

    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_cds_chat] = lambda: chat
    resp = TestClient(app).post(
        "/cds-services/medswin-evidence",
        json={"hook": "patient-view", "hookInstance": "h", "context": {"clinicalQuestion": "x " * 3500}},
    )
    assert resp.status_code == 422
    assert called == []


def test_the_app_refuses_an_oversized_chat_body_and_hides_input_in_422s():
    from app.main import app

    client = TestClient(app)
    big = '{"query": "' + "x" * (2 * 1024 * 1024) + '", "user_id": "u", "org_id": "o"}'
    resp = client.post("/api/v1/pipelines/naive/chat", content=big, headers={"content-type": "application/json"})
    assert resp.status_code == 413
    phi = "Patient John Citizen DOB 01/02/1960 " + "y" * 7000
    resp = client.post("/api/v1/pipelines/naive/chat", json={"query": phi, "user_id": "u", "org_id": "o"})
    assert resp.status_code == 422
    assert "John Citizen" not in resp.text
