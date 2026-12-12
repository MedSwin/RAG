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
