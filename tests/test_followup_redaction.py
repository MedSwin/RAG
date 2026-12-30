"""Earlier turns are patient text too: nothing in them may reach a hosted model (ADR 0007)."""

import asyncio

import numpy as np

from tests.test_medswin_orchestrator import _no_passage_orchestrator
from tests.test_naive_rag import FakeLLM, FakeDense, RecordingTraceRepo, EmptyRepo
from app.medswin.naive import NaiveRAGOrchestrator

FIRST = "Can Margaret Okonkwo-Hale of 27 Wattle Grove, Ballarat take ibuprofen?"
# The stored answer repeats the name with no title or label around it.
ANSWER = "Margaret should avoid ibuprofen while taking warfarin."
FOLLOW_UP = "What about her INR, and can Margaret have paracetamol?"
SECRETS = ("Margaret", "Okonkwo", "Wattle", "Ballarat")


async def _history(*_args, **_kwargs):
    return [{"query": FIRST, "final_answer": ANSWER}]


def _leaks(sent):
    return [secret for secret in SECRETS if secret in sent]


def test_two_stage_sends_no_earlier_identifier_to_a_hosted_model():
    orchestrator = _no_passage_orchestrator([], chunks_in_org=40)
    orchestrator.supervisor.backend = "openai_compat"
    orchestrator.trace_repo.get_by_session_id = _history
    seen = []
    normalize = orchestrator.normalizer.normalize

    async def record(query, trace):
        seen.append(query)
        return await normalize(query, trace)

    orchestrator.normalizer.normalize = record
    asyncio.run(orchestrator.chat(query=FOLLOW_UP, user_id="u1", org_id="org1", session_id="s1"))
    assert "Earlier in this conversation" in seen[0] and "ibuprofen" in seen[0]
    assert _leaks(seen[0]) == []


def test_naive_sends_no_earlier_identifier_to_a_hosted_model():
    class Embed:
        texts = []

        async def embed(self, texts):
            self.texts.extend(texts)
            return [np.array([1.0, 0.0], dtype=np.float32)]

    llm, embed = FakeLLM(), Embed()
    llm.backend = "openai_compat"
    orchestrator = NaiveRAGOrchestrator(embedding_client=embed, llm_client=llm, dense_retriever=FakeDense())
    orchestrator.session_repo = EmptyRepo()
    orchestrator.trace_repo = RecordingTraceRepo()
    orchestrator.trace_repo.get_by_session_id = _history
    asyncio.run(orchestrator.chat(query=FOLLOW_UP, user_id="u1", org_id="org1", session_id="s1"))
    sent = str([call["messages"] for call in llm.calls]) + str(embed.texts)
    assert "ibuprofen" in sent
    assert _leaks(sent) == []


def test_a_listed_given_name_takes_its_surname_with_it():
    from app.safety.deidentify import deidentify_patient_text

    assert deidentify_patient_text("Can Margaret Okonkwo-Hale take ibuprofen?") == "Can [REDACTED_NAME] take ibuprofen?"
    assert deidentify_patient_text("Is Pieter van der Merwe on warfarin?") == "Is [REDACTED_NAME] on warfarin?"
    # Clinical words and abbreviations after a name stay.
    assert deidentify_patient_text("Does Margaret Warfarin INR need checking?") == "Does [REDACTED_NAME] Warfarin INR need checking?"


def test_a_brand_after_a_given_name_is_not_taken_for_a_surname():
    from app.safety.deidentify import deidentify_patient_text

    for brand in ("Clexane", "Ventolin", "Jardiance", "Ozempic", "Nexium"):
        for text in (f"Give Thomas {brand} 40 mg.", f"Can Thomas {brand} be continued?", f"Is Thomas {brand} use still needed?",
                     f"Can Thomas {brand} start tonight?", f"Does Thomas {brand} have a PBS listing?"):
            assert brand in deidentify_patient_text(text), text
