"""API audit F-08: chat, compare and CDS Hooks evidence calls are admitted up to a limit, then 429."""

import asyncio

from fastapi.testclient import TestClient

from app.api.admission import chat_pool
from app.api.v1.endpoints import pipelines
from app.core.config import settings
from app.main import app


def test_retrieval_and_embedding_share_the_caller_quota(monkeypatch):
    from app.api.admission import caller_quota

    monkeypatch.setattr(settings, "CHAT_PER_CALLER_PER_MINUTE", 1)
    caller_quota.reset()
    client = TestClient(app)
    first = client.post("/api/v1/embedding/embed", json={"text": "metformin"})
    second = client.post("/api/v1/embedding/embed", json={"text": "metformin"})
    assert first.status_code != 429
    assert second.status_code == 429
    assert second.headers.get("retry-after")
    caller_quota.reset()


def test_a_full_chat_pool_answers_429_with_retry_after(monkeypatch):
    monkeypatch.setattr(settings, "CHAT_MAX_CONCURRENCY", 2)
    called = []

    async def fake_chat(pipeline, request):
        called.append(pipeline)
        return pipelines._failed_compare_arm(pipeline, RuntimeError("stub"))

    monkeypatch.setattr(pipelines, "_chat", fake_chat)
    client = TestClient(app)
    monkeypatch.setattr(chat_pool, "in_use", 2)
    body = {"query": "Is metformin first-line?", "user_id": "u", "org_id": "o"}
    for path in ("/api/v1/pipelines/two-stage/chat", "/api/v1/pipelines/compare"):
        resp = client.post(path, json=body)
        assert resp.status_code == 429 and resp.headers["retry-after"] == "60"
        assert resp.headers["content-type"].startswith("application/problem+json")
    assert called == []

    monkeypatch.setattr(chat_pool, "in_use", 1)
    assert client.post("/api/v1/pipelines/two-stage/chat", json=body).status_code == 200
    assert chat_pool.in_use == 1  # the slot is given back


def test_a_slot_is_released_when_the_work_fails_or_is_cancelled():
    async def go():
        start = chat_pool.in_use
        try:
            async with chat_pool.slot("test"):
                raise RuntimeError("boom")
        except RuntimeError:
            pass

        async def held():
            async with chat_pool.slot("test"):
                await asyncio.sleep(10)

        task = asyncio.ensure_future(held())
        await asyncio.sleep(0)
        assert chat_pool.in_use == start + 1
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return start, chat_pool.in_use

    start, end = asyncio.run(go())
    assert start == end


def test_the_cds_evidence_service_shares_the_pool(monkeypatch):
    from app.api.cds import get_cds_chat

    async def never(**kwargs):
        raise AssertionError("should not run")

    app.dependency_overrides[get_cds_chat] = lambda: never
    monkeypatch.setattr(settings, "CHAT_MAX_CONCURRENCY", 1)
    monkeypatch.setattr(chat_pool, "in_use", 1)
    try:
        resp = TestClient(app).post(
            "/cds-services/medswin-evidence",
            json={"hook": "patient-view", "hookInstance": "h1", "context": {"userId": "Practitioner/1", "patientId": "p1", "question": "Is metformin first-line?"}},
        )
    finally:
        app.dependency_overrides.clear()
    assert resp.status_code == 429


def test_one_caller_cannot_exceed_the_per_minute_chat_quota(monkeypatch):
    monkeypatch.setattr(settings, "CHAT_PER_CALLER_PER_MINUTE", 2)
    monkeypatch.setattr(settings, "CHAT_MAX_CONCURRENCY", 8)

    async def fake_chat(pipeline, request):
        return pipelines._failed_compare_arm(pipeline, RuntimeError("stub"))

    monkeypatch.setattr(pipelines, "_chat", fake_chat)
    from app.api.admission import caller_quota

    caller_quota.reset()
    client = TestClient(app)
    body = {"query": "Is metformin first-line?", "user_id": "quota-user", "org_id": "o"}
    assert client.post("/api/v1/pipelines/two-stage/chat", json=body).status_code == 200
    assert client.post("/api/v1/pipelines/two-stage/chat", json=body).status_code == 200
    blocked = client.post("/api/v1/pipelines/two-stage/chat", json=body)
    assert blocked.status_code == 429
    assert blocked.headers["retry-after"]
    other = {"query": "Is metformin first-line?", "user_id": "other-user", "org_id": "o"}
    assert client.post("/api/v1/pipelines/two-stage/chat", json=other).status_code == 200
    caller_quota.reset()
