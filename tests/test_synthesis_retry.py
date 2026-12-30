import asyncio

import pytest

from app.agents.synthesis import SynthesisAgent
from app.schemas.enums import SourceType
from app.schemas.evidence import CandidatePassage, EvidenceBundle


class Client:
    backend = "openai_compat"

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = 0

    async def call_llm(self, messages, **kwargs):
        self.calls += 1
        return {"content": self.replies.pop(0)}


@pytest.fixture(autouse=True)
def _no_premise_check(monkeypatch):
    # These tests script the synthesis replies; the premise step would take one of them.
    from app.core.config import settings

    monkeypatch.setattr(settings, "PREMISE_CHECK_ENABLED", False)


def _run(client):
    agent = SynthesisAgent(client)
    return asyncio.run(agent.synthesize_with_artifact("Is X a factor?", EvidenceBundle(passages=[CandidatePassage(chunk_id="lit-1", doc_id="d", source_type=SourceType.LIT, text="X is a factor.")], total_tokens=5, cpg_count=0, emr_count=0, lit_count=1)))


def test_a_cut_off_hosted_reply_is_retried_once():
    client = Client(['{\n  "answer": "Ye', '{"answer": "Insufficient.", "insufficient_evidence": true}'])
    _run(client)
    assert client.calls == 2


def test_two_bad_replies_end_in_a_clean_abstention_not_an_exception():
    client = Client(['{"answer": "cut', "not json"])
    text, _, artifact = _run(client)
    assert client.calls == 2
    assert artifact.abstained is True


class LengthClient:
    """Replies carry a finish_reason, as the OpenAI-compatible backend reports it."""

    backend = "openai_compat"

    def __init__(self, replies):
        self.replies = list(replies)
        self.max_tokens_sent = []

    async def call_llm(self, messages, **kwargs):
        self.max_tokens_sent.append(kwargs.get("max_tokens"))
        content, finish_reason = self.replies.pop(0)
        return {"content": content, "generation": {"finish_reason": finish_reason}}


def test_a_hosted_reply_cut_at_the_token_limit_is_retried_once_with_a_larger_cap():
    client = LengthClient(
        [
            ('{"answer": "X is a factor', "length"),
            ('{"answer": "X is a factor.", "insufficient_evidence": false}', "stop"),
        ]
    )
    _, _, artifact = _run(client)
    assert len(client.max_tokens_sent) == 2
    assert client.max_tokens_sent[0] is None
    assert client.max_tokens_sent[1] is not None and client.max_tokens_sent[1] > 1024
    assert artifact.abstained is False


def test_a_hosted_reply_cut_at_the_limit_twice_still_ends_in_a_clean_abstention():
    client = LengthClient([('{"answer": "X is', "length"), ('{"answer": "X is a fac', "length")])
    _, _, artifact = _run(client)
    assert len(client.max_tokens_sent) == 2
    assert artifact.abstained is True


def test_a_local_reply_cut_at_the_limit_is_not_retried(monkeypatch):
    from app.agents import synthesis

    class LocalClient(LengthClient):
        backend = "medswin_local"

    monkeypatch.setattr(synthesis, "_LOCAL_BACKENDS", frozenset({"medswin_local"}) | set(synthesis._LOCAL_BACKENDS))
    client = LocalClient([('{"answer": "X is', "length")])
    _run(client)
    assert client.max_tokens_sent == [None]


class StreamClient:
    """A hosted stream whose reply is cut at the output cap; the retry is a plain call with a larger cap."""

    backend = "openai_compat"

    def __init__(self):
        self.max_tokens_sent = []

    async def stream_llm(self, messages, json_schema=None, temperature=None, max_tokens=None, request_id=None, info=None):
        if info is not None:
            info["finish_reason"] = "length"
        yield '{"answer": "X is a factor'

    async def call_llm(self, messages, **kwargs):
        self.max_tokens_sent.append(kwargs.get("max_tokens"))
        return {
            "content": '{"answer": "X is a factor.", "insufficient_evidence": false}',
            "generation": {"finish_reason": "stop"},
        }


def test_a_streamed_hosted_reply_cut_at_the_limit_is_retried_with_a_larger_cap(monkeypatch):
    from app.core import progress

    monkeypatch.setattr(progress, "active", lambda: True)
    client = StreamClient()
    _, _, artifact = _run(client)
    assert len(client.max_tokens_sent) == 1
    assert client.max_tokens_sent[0] is not None and client.max_tokens_sent[0] > 1024
    assert artifact.abstained is False
