"""The streamed chat route and the sentence reader behind it. No network, no model."""

import json

import pytest
from fastapi.testclient import TestClient

from app.agents.answer_stream import AnswerSentences, flag_first
from app.api.admission import chat_pool
from app.api.v1.endpoints import pipelines
from app.core import progress
from app.main import app
from app.schemas import PipelineId

URL = "/api/v1/pipelines/full/chat/stream"
BODY = {"query": "Does aspirin prevent stroke?", "user_id": "u", "org_id": "o"}


def _events(text):
    out = []
    for block in text.split("\n\n"):
        lines = [line for line in block.split("\n") if line and not line.startswith(":")]
        if not lines:
            continue
        name = next(line[len("event: "):] for line in lines if line.startswith("event: "))
        data = next(line[len("data: "):] for line in lines if line.startswith("data: "))
        out.append((name, json.loads(data)))
    return out


class _Orchestrator:
    def __init__(self, error=None):
        self.error = error

    async def chat(self, **kwargs):
        progress.status("searching")
        progress.delta("First line.\nSecond line.")
        if self.error:
            raise self.error
        return pipelines._failed_compare_arm(PipelineId.FULL, RuntimeError("stub"))


def test_the_stream_sends_progress_then_text_then_the_full_response(monkeypatch):
    monkeypatch.setattr(pipelines, "_orchestrator", lambda _p: _Orchestrator())
    before = chat_pool.in_use
    resp = TestClient(app).post(URL, json=BODY)
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    events = _events(resp.text)
    assert [name for name, _ in events] == ["status", "status", "delta", "final"]
    assert [data["stage"] for name, data in events if name == "status"] == ["understanding", "searching"]
    assert events[2][1] == {"text": "First line.\nSecond line."}
    assert events[-1][1]["pipeline"] == "full"
    assert events[-1][1]["trace_id"]
    assert chat_pool.in_use == before


def test_a_failure_is_an_error_event_without_internal_detail(monkeypatch):
    monkeypatch.setattr(pipelines, "_orchestrator", lambda _p: _Orchestrator(RuntimeError("secret host name")))
    before = chat_pool.in_use
    resp = TestClient(app).post(URL, json=BODY)
    name, data = _events(resp.text)[-1]
    assert name == "error"
    assert data == {"detail": "full pipeline failed", "status": 500, "retryable": True}
    assert "secret host name" not in resp.text
    assert chat_pool.in_use == before


def test_a_numbered_stream_can_be_resumed_after_the_caller_leaves(monkeypatch):
    import asyncio

    started = asyncio.Event()
    release = asyncio.Event()

    class Slow(_Orchestrator):
        async def chat(self, **kwargs):
            progress.status("searching")
            started.set()
            await release.wait()
            progress.delta("Resumed line.")
            return pipelines._failed_compare_arm(PipelineId.FULL, RuntimeError("stub"))

    monkeypatch.setattr(pipelines, "_orchestrator", lambda _p: Slow())
    body = {**BODY, "run_id": "run-resume-1"}

    async def run():
        from httpx import ASGITransport, AsyncClient

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            first = asyncio.create_task(client.post(URL, json=body, headers={"X-Medswin-Run": "run-resume-1"}))
            await asyncio.wait_for(started.wait(), 5)
            first.cancel()
            try:
                await first
            except (asyncio.CancelledError, Exception):
                pass
            release.set()
            resumed = await client.get(
                "/api/v1/pipelines/full/chat/runs/run-resume-1",
                params={"user_id": "u", "org_id": "o"},
            )
            return resumed

    resumed = asyncio.run(run())
    assert resumed.status_code == 200
    events = _events(resumed.text)
    assert any(name == "delta" and data.get("text") == "Resumed line." for name, data in events)
    assert events[-1][0] == "final"


def test_stopping_a_numbered_run_cancels_the_server_work(monkeypatch):
    import asyncio

    started = asyncio.Event()
    cancelled = asyncio.Event()

    class Slow(_Orchestrator):
        async def chat(self, **kwargs):
            progress.status("searching")
            started.set()
            try:
                await asyncio.sleep(30)
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return pipelines._failed_compare_arm(PipelineId.FULL, RuntimeError("stub"))

    monkeypatch.setattr(pipelines, "_orchestrator", lambda _p: Slow())
    body = {**BODY, "run_id": "run-cancel-1"}

    async def run():
        from httpx import ASGITransport, AsyncClient

        transport = ASGITransport(app=app)
        async with AsyncClient(transport=transport, base_url="http://test") as client:
            first = asyncio.create_task(client.post(URL, json=body, headers={"X-Medswin-Run": "run-cancel-1"}))
            await asyncio.wait_for(started.wait(), 5)
            stopped = await client.post(
                "/api/v1/pipelines/full/chat/runs/run-cancel-1/cancel",
                json={"user_id": "u", "org_id": "o"},
            )
            await asyncio.wait_for(cancelled.wait(), 5)
            first.cancel()
            try:
                await first
            except (asyncio.CancelledError, Exception):
                pass
            return stopped

    stopped = asyncio.run(run())
    assert stopped.status_code == 200
    assert stopped.json() == {"cancelled": True, "run_id": "run-cancel-1"}


def test_a_full_pool_refuses_before_the_stream_opens(monkeypatch):
    monkeypatch.setattr(chat_pool, "in_use", chat_pool.limit)
    resp = TestClient(app).post(URL, json=BODY)
    assert resp.status_code == 429
    assert resp.headers["retry-after"]


def test_progress_without_a_listener_does_nothing():
    assert progress.active() is False
    progress.status("writing")
    progress.delta("text")


def _feed(reply, size):
    reader = AnswerSentences()
    out = []
    for start in range(0, len(reply), size):
        out.extend(reader.feed(reply[start:start + size]))
    return out


@pytest.mark.parametrize("size", [1, 2, 7, 1000])
def test_sentences_come_out_whole_at_any_chunk_size(size):
    answer = 'Aspirin "low dose" helps \u2265 1 group \U0001f642. Bleeding risk rises.\nReview yearly.'
    for ascii_only in (True, False):
        reply = json.dumps({"insufficient_evidence": False, "answer": answer, "next_steps": []}, ensure_ascii=ascii_only)
        assert _feed(reply, size) == [
            'Aspirin "low dose" helps \u2265 1 group \U0001f642.',
            "Bleeding risk rises.",
            "Review yearly.",
        ]


def test_an_unfinished_sentence_is_held_back():
    reader = AnswerSentences()
    assert reader.feed('{"insufficient_evidence": false, "answer": "Give 5') == []
    assert reader.feed('0 mg daily. Then rev') == ["Give 50 mg daily."]
    assert reader.feed('iew."}') == ["Then review."]


def test_nothing_is_released_when_the_model_says_evidence_is_insufficient():
    assert _feed('{"insufficient_evidence": true, "answer": "Take it. Now."}', 5) == []


def test_text_waits_for_the_insufficient_flag_when_it_comes_last():
    reader = AnswerSentences()
    assert reader.feed('{"answer": "One. Two.", ') == []
    assert reader.feed('"insufficient_evidence": false}') == ["One.", "Two."]


def test_flag_first_changes_the_order_only():
    from app.services.prompts.answer import SCHEMA

    ordered = flag_first(SCHEMA)
    assert next(iter(ordered["properties"])) == "insufficient_evidence"
    assert ordered["properties"] == SCHEMA["properties"]
    assert ordered["required"] == SCHEMA["required"]


@pytest.mark.asyncio
async def test_listening_synthesis_holds_answer_text_until_the_claim_check():
    from app.agents.synthesis import SynthesisAgent
    from app.schemas.enums import SourceType
    from app.schemas.evidence import CandidatePassage, EvidenceBundle

    reply = json.dumps(
        {
            "insufficient_evidence": False,
            "answer": "Tecovirimat is approved for smallpox. Give tecovirimat 60 mg/kg/day.",
            "evidence_used": [{"chunk_id": "lit-7", "use": "approval"}],
            "uncertainty": "low",
            "contraindications_risks": [],
            "next_steps": [],
        }
    )

    class _StreamClient:
        backend = "openai_compat"

        async def call_llm(self, messages, json_schema=None, **kwargs):
            raise AssertionError("a listening chat must read the model stream")

        async def stream_llm(self, messages, json_schema=None, **kwargs):
            for start in range(0, len(reply), 11):
                yield reply[start:start + 11]

    bundle = EvidenceBundle(
        passages=[
            CandidatePassage(
                chunk_id="lit-7",
                doc_id="d",
                source_type=SourceType.LIT,
                text="Tecovirimat is approved for smallpox.",
            )
        ],
        total_tokens=10,
        cpg_count=0,
        emr_count=0,
        lit_count=1,
    )
    deltas = []

    def listener(event, data):
        if event == "delta":
            deltas.append(data["text"])

    with progress.listening(listener):
        _rendered, _provenance, artifact = await SynthesisAgent(_StreamClient()).synthesize_with_artifact(
            "What is tecovirimat approved for?", bundle
        )

    assert artifact.abstained is False
    assert "approved for smallpox" in artifact.content
    assert "60 mg" not in artifact.content
    assert deltas == []


@pytest.mark.asyncio
async def test_synthesis_streams_only_sentences_that_pass_the_checks():
    from app.agents.synthesis import SynthesisAgent
    from app.schemas.enums import SourceType
    from app.schemas.evidence import CandidatePassage, EvidenceBundle

    reply = json.dumps(
        {
            "insufficient_evidence": False,
            "answer": "Tecovirimat is approved for smallpox. Give tecovirimat 60 mg/kg/day.",
            "evidence_used": [{"chunk_id": "lit-7", "use": "approval"}],
            "uncertainty": "low",
            "contraindications_risks": [],
            "next_steps": [],
        }
    )

    class _StreamClient:
        backend = "openai_compat"

        async def call_llm(self, messages, json_schema=None, **kwargs):
            raise AssertionError("a listening chat must read the model stream")

        async def stream_llm(self, messages, json_schema=None, **kwargs):
            for start in range(0, len(reply), 11):
                yield reply[start:start + 11]

    bundle = EvidenceBundle(
        passages=[
            CandidatePassage(
                chunk_id="lit-7",
                doc_id="d",
                source_type=SourceType.LIT,
                text="Tecovirimat is approved for smallpox.",
            )
        ],
        total_tokens=10,
        cpg_count=0,
        emr_count=0,
        lit_count=1,
    )
    deltas = []

    def listener(event, data):
        if event == "delta":
            deltas.append(data["text"])

    with progress.listening(listener):
        _rendered, _provenance, artifact = await SynthesisAgent(_StreamClient()).synthesize_with_artifact(
            "What is tecovirimat approved for?", bundle
        )

    assert artifact.abstained is False
    assert deltas == []
    assert "approved for smallpox" in artifact.content
    assert "60 mg" not in artifact.content


@pytest.mark.asyncio
async def test_local_streamed_synthesis_calls_the_generator_once():
    from app.agents.synthesis import SynthesisAgent
    from app.schemas.enums import SourceType
    from app.schemas.evidence import CandidatePassage, EvidenceBundle

    reply = json.dumps(
        {
            "insufficient_evidence": False,
            "answer": "Tecovirimat is approved for smallpox.",
            "evidence_used": [{"chunk_id": "lit-7", "use": "approval"}],
            "uncertainty": "low",
            "contraindications_risks": [],
            "next_steps": [],
        }
    )

    class _Local:
        backend = "medswin_local"

        def __init__(self):
            self.calls = 0
            self.streams = 0

        async def call_llm(self, messages, json_schema=None, **kwargs):
            self.calls += 1
            return {"content": reply}

        async def stream_llm(self, messages, json_schema=None, **kwargs):
            self.streams += 1
            if False:
                yield ""

    client = _Local()
    bundle = EvidenceBundle(
        passages=[
            CandidatePassage(
                chunk_id="lit-7",
                doc_id="d",
                source_type=SourceType.LIT,
                text="Tecovirimat is approved for smallpox.",
            )
        ],
        total_tokens=10,
        cpg_count=0,
        emr_count=0,
        lit_count=1,
    )
    with progress.listening(lambda *_args: None):
        await SynthesisAgent(client).synthesize_with_artifact("What is tecovirimat approved for?", bundle)
    assert client.streams == 0
    assert client.calls == 1


def test_a_run_id_in_use_by_someone_else_is_a_conflict(monkeypatch):
    monkeypatch.setattr(pipelines, "_orchestrator", lambda _p: _Orchestrator())
    body = {**BODY, "run_id": "run-owned-1"}
    client = TestClient(app)
    assert client.post(URL, json=body).status_code == 200
    other = client.post(URL, json={**body, "user_id": "someone-else"})
    assert other.status_code == 409
    assert "Retry-After" not in other.headers


def test_a_run_refused_before_it_started_can_be_sent_again(monkeypatch):
    from app.api import chat_runs

    class _Full:
        def slot(self, _name):
            from fastapi import HTTPException

            raise HTTPException(status_code=429, detail="busy", headers={"Retry-After": "5"})

    monkeypatch.setattr(pipelines, "chat_pool", _Full())
    response = TestClient(app).post(URL, json={**BODY, "run_id": "run-refused-1"})
    assert response.status_code == 429
    assert chat_runs.get_run("run-refused-1") is None
