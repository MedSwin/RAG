"""A signed-in clinician may ask about a patient only when the care team lists them."""

import time

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.main import app
from app.schemas.evidence import EvidenceBundle
from app.schemas.traces import ChatResponse
from tests.test_auth import _token


@pytest.fixture
def auth_on(monkeypatch):
    monkeypatch.setattr(settings, "ENABLE_AUTH", True)
    monkeypatch.setattr(settings, "AUTH_JWT_SECRET", "clinical-secret-value")
    monkeypatch.setattr(settings, "AUTH_JWT_ALGORITHM", "HS256")
    monkeypatch.setattr(settings, "AUTH_JWT_AUDIENCE", None)
    monkeypatch.setattr(settings, "AUTH_JWT_ISSUER", None)


def _headers():
    now = int(time.time())
    token = _token(
        "clinical-secret-value",
        {"sub": "dr-chen", "org_id": "clinic-1", "role": "clinician", "exp": now + 60},
    )
    return {"Authorization": f"Bearer {token}"}


def test_a_clinician_outside_the_care_team_cannot_ask_about_the_patient(auth_on, monkeypatch):
    async def deny(org_id, user_id, patient_id):
        return False

    monkeypatch.setattr("app.api.tenant.care_team_allows", deny)
    resp = TestClient(app).post(
        "/api/v1/pipelines/full/chat",
        headers=_headers(),
        json={
            "query": "What is this patient's potassium?",
            "user_id": "dr-chen",
            "org_id": "clinic-1",
            "patient_id": "pt-1",
        },
    )
    assert resp.status_code == 403
    assert "care team" in str(resp.json().get("detail", "")).lower()


def test_a_clinician_on_the_care_team_may_ask(auth_on, monkeypatch):
    async def allow(org_id, user_id, patient_id):
        return user_id == "dr-chen" and patient_id == "pt-1"

    monkeypatch.setattr("app.api.tenant.care_team_allows", allow)

    class Stub:
        async def chat(self, **kwargs):
            return ChatResponse(
                answer="Checked.",
                evidence_bundle=EvidenceBundle(
                    passages=[], total_tokens=0, cpg_count=0, emr_count=0, lit_count=0
                ),
                trace_id="t-care",
            )

    monkeypatch.setattr("app.api.v1.endpoints.pipelines.get_full", lambda: Stub())
    resp = TestClient(app).post(
        "/api/v1/pipelines/full/chat",
        headers=_headers(),
        json={
            "query": "What is this patient's potassium?",
            "user_id": "dr-chen",
            "org_id": "clinic-1",
            "patient_id": "pt-1",
        },
    )
    assert resp.status_code == 200


def test_a_clinician_outside_the_care_team_cannot_run_a_differential_on_the_patient(auth_on, monkeypatch):
    async def deny(org_id, user_id, patient_id):
        return False

    monkeypatch.setattr("app.api.tenant.care_team_allows", deny)
    resp = TestClient(app).post(
        "/api/v1/differential",
        headers=_headers(),
        json={
            "presentation": "Sudden severe headache and neck stiffness this morning.",
            "user_id": "dr-chen",
            "org_id": "clinic-1",
            "patient_id": "pt-1",
        },
    )
    assert resp.status_code == 403
    assert "care team" in str(resp.json().get("detail", "")).lower()


def test_resuming_a_run_checks_the_care_team_again(auth_on, monkeypatch):
    from app.api import chat_runs

    member = [True]

    async def allow(org_id, user_id, patient_id):
        return member[0]

    monkeypatch.setattr("app.api.tenant.care_team_allows", allow)
    chat_runs._runs.clear()
    run = chat_runs.start_run("run-care-1", "dr-chen", "clinic-1", "full", "pt-1")
    run.append('event: final\ndata: {"answer": "potassium 5.1"}\n\n')
    run.finish()
    url = "/api/v1/pipelines/full/chat/runs/run-care-1"
    params = {"user_id": "dr-chen", "org_id": "clinic-1"}
    client = TestClient(app)
    assert client.get(url, params=params, headers=_headers()).status_code == 200

    member[0] = False
    refused = client.get(url, params=params, headers=_headers())
    assert refused.status_code == 403
    assert "potassium" not in refused.text
    chat_runs._runs.clear()


def test_a_run_id_cannot_be_reused_without_its_patient():
    from app.api import chat_runs

    chat_runs._runs.clear()
    chat_runs.start_run("run-care-2", "u", "o", "full", "pt-1")
    for patient in (None, "pt-2"):
        with pytest.raises(chat_runs.RunIdInUse):
            chat_runs.start_run("run-care-2", "u", "o", "full", patient)
    chat_runs._runs.clear()
