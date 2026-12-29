"""Story S-budget-2: a caller who disconnects stops the request's model work."""

import asyncio
import json

from app.api.v1.endpoints import pipelines


def test_a_disconnect_cancels_the_orchestration_through_the_real_middleware(monkeypatch):
    from app.main import app

    state = {"started": False, "cancelled": False}

    async def slow_chat(pipeline, request):
        state["started"] = True
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            state["cancelled"] = True
            raise

    monkeypatch.setattr(pipelines, "_chat", slow_chat)
    body = json.dumps({"query": "Is metformin first-line?", "user_id": "u", "org_id": "o"}).encode()
    sent = []

    async def run():
        delivered = False
        closed_at = asyncio.get_running_loop().time() + 0.3  # the clinician closes the page

        async def receive():
            # Like uvicorn: a queued disconnect is returned at once; before it, receive waits.
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            while asyncio.get_running_loop().time() < closed_at:
                await asyncio.sleep(0.01)
            return {"type": "http.disconnect"}

        async def send(message):
            sent.append(message)

        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
            "scheme": "http", "path": "/api/v1/pipelines/two-stage/chat", "raw_path": b"/api/v1/pipelines/two-stage/chat",
            "query_string": b"", "root_path": "",
            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
            "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8000),
        }
        await asyncio.wait_for(app(scope, receive, send), timeout=10)

    asyncio.run(run())
    assert state["started"] and state["cancelled"]
    assert not [m for m in sent if m["type"] == "http.response.start"]  # nobody left to answer


def test_a_stream_disconnect_cancels_the_detached_worker(monkeypatch):
    from app.main import app

    state = {"started": False, "cancelled": False}

    async def slow_chat(pipeline, request):
        state["started"] = True
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            state["cancelled"] = True
            raise

    monkeypatch.setattr(pipelines, "_chat", slow_chat)
    body = json.dumps({"query": "Is metformin first-line?", "user_id": "u", "org_id": "o"}).encode()

    async def run():
        delivered = False
        closed_at = asyncio.get_running_loop().time() + 0.3

        async def receive():
            nonlocal delivered
            if not delivered:
                delivered = True
                return {"type": "http.request", "body": body, "more_body": False}
            while asyncio.get_running_loop().time() < closed_at:
                await asyncio.sleep(0.01)
            return {"type": "http.disconnect"}

        async def send(message):
            return None

        scope = {
            "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
            "scheme": "http", "path": "/api/v1/pipelines/full/chat/stream",
            "raw_path": b"/api/v1/pipelines/full/chat/stream",
            "query_string": b"", "root_path": "",
            "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())],
            "client": ("127.0.0.1", 50000), "server": ("127.0.0.1", 8000),
        }
        await asyncio.wait_for(app(scope, receive, send), timeout=10)

    asyncio.run(run())
    assert state["started"] and state["cancelled"]


def test_a_request_that_finishes_is_answered_normally(monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import app
    from app.schemas.enums import PipelineId

    async def quick_chat(pipeline, request):
        return pipelines._failed_compare_arm(PipelineId.TWO_STAGE, RuntimeError("stub"))

    monkeypatch.setattr(pipelines, "_chat", quick_chat)
    resp = TestClient(app).post("/api/v1/pipelines/two-stage/chat", json={"query": "q", "user_id": "u", "org_id": "o"})
    assert resp.status_code == 200 and resp.json()["degraded_mode"]["error"] is True
