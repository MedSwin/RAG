"""The hosted yes/no decision (ADR 0006): FreeRouter decides, the local model writes."""

import asyncio
import json

import httpx
import pytest

from app.agents import decision
from app.agents.synthesis import SynthesisAgent, _exact_verdict
from app.core.config import settings
from app.schemas.enums import SourceType
from app.schemas.evidence import CandidatePassage, EvidenceBundle

PASSAGE = "Lithium did not slow disease progression in a randomised trial of 214 patients with ALS. Call 0412 345 678."


@pytest.fixture
def decision_on(monkeypatch):
    monkeypatch.setattr(settings, "DECISION_MODEL_ENABLED", True)
    monkeypatch.setattr(settings, "FREE_ROUTER_API_URL", "https://router.test/v1")
    monkeypatch.setattr(settings, "FREE_ROUTER_API_KEY", "sk-fr-test")
    monkeypatch.setattr(settings, "DECISION_MIN_PROBABILITY", 0.8)


def _answer(choice, probability):
    rest = (1.0 - probability) / 3
    values = ["supports", "refutes", "mixed", "not_addressed"]
    return {
        "answers": [
            {
                "type": "choice",
                "name": "stance",
                "choice": choice,
                "probabilities": [{"value": v, "probability": probability if v == choice else rest} for v in values],
                "confidence": probability,
            }
        ]
    }


def _transport(replies, seen=None):
    replies = list(replies)

    def handler(request):
        if seen is not None:
            seen.append(json.loads(request.content))
        status, body = replies.pop(0)
        return httpx.Response(status, json=body, headers={"x-freerouter-resolved-model": "google/gemini-3.5-flash-lite"})

    return httpx.MockTransport(handler)


def _bundle(source=SourceType.LIT):
    passage = CandidatePassage(chunk_id="lit-1", doc_id="d", source_type=source, text=PASSAGE, calibrated_score=0.9)
    return EvidenceBundle(passages=[passage], total_tokens=5, cpg_count=0, emr_count=0, lit_count=1)


def test_a_confident_refutation_is_a_no_and_only_redacted_text_leaves(decision_on):
    seen = []
    result = asyncio.run(
        decision.decide_yes_no("Is lithium effective for ALS?", _bundle().passages, _transport([(200, _answer("refutes", 0.9))], seen))
    )
    assert result["status"] == "decided" and result["verdict"] == "no"
    assert result["resolved_model"] == "google/gemini-3.5-flash-lite"
    sent = seen[0]["input"]
    assert "0412 345 678" not in sent and "Lithium did not slow" in sent
    assert seen[0]["model"] == "fr-decider"


def test_a_low_probability_call_or_no_stance_withholds_the_verdict(decision_on):
    low = asyncio.run(decision.decide_yes_no("Is X effective?", _bundle().passages, _transport([(200, _answer("supports", 0.7))])))
    assert low["status"] == "not_settled" and low["verdict"] is None
    unset = asyncio.run(decision.decide_yes_no("Is X effective?", _bundle().passages, _transport([(200, _answer("not_addressed", 0.9))])))
    assert unset["status"] == "not_settled"
    assert "Do not begin" in decision.guidance(unset)


def test_an_outage_retries_once_then_leaves_the_verdict_to_the_local_model(decision_on):
    result = asyncio.run(decision.decide_yes_no("Is X effective?", _bundle().passages, _transport([(503, {}), (503, {})])))
    assert result["status"] == "error" and result["verdict"] is None
    assert decision.guidance(result) == ""
    recovered = asyncio.run(
        decision.decide_yes_no("Is X effective?", _bundle().passages, _transport([(429, {}), (200, _answer("supports", 0.95))]))
    )
    assert recovered["verdict"] == "yes"


def test_patient_questions_and_chart_evidence_stay_local(decision_on):
    assert decision.applies("Is lithium effective for ALS?", _bundle().passages)
    assert not decision.applies("Is lithium effective for ALS?\n\nPatient chart:\neGFR 25", _bundle().passages)
    assert not decision.applies("Is lithium effective for ALS?", _bundle(SourceType.EMR).passages)
    assert not decision.applies("Which drugs treat ALS?", _bundle().passages)


def test_without_a_key_the_step_is_off(monkeypatch):
    monkeypatch.setattr(settings, "DECISION_MODEL_ENABLED", True)
    monkeypatch.setattr(settings, "FREE_ROUTER_API_KEY", None)
    assert not decision.decision_available()
    assert not decision.applies("Is lithium effective for ALS?", _bundle().passages)


class Client:
    backend = "openai_compat"

    def __init__(self, reply):
        self.reply = reply
        self.messages = []

    async def call_llm(self, messages, **kwargs):
        self.messages.append(messages)
        return {"content": self.reply}


def test_the_decision_guides_the_answer_sets_the_verdict_and_records_agreement(decision_on, monkeypatch):
    async def fake(query, passages):
        return {"status": "decided", "verdict": "no", "choice": "refutes", "probability": 0.9, "model": "fr-decider"}

    monkeypatch.setattr(decision, "decide_yes_no", fake)
    reply = json.dumps({"answer": "No. Lithium did not slow ALS progression [lit-1].", "exact_answer": "yes", "evidence_used": ["lit-1"], "insufficient_evidence": False})
    client = Client(reply)
    _, _, artifact = asyncio.run(SynthesisAgent(client).synthesize_with_artifact("Is lithium effective for ALS?", _bundle(), benchmark=True))
    assert "Begin the answer with 'No'" in client.messages[0][-1]["content"]
    assert artifact.exact_answer == "no"
    assert artifact.decision_check["text_agrees"] is True


def test_the_benchmark_verdict_follows_the_decision_only_when_it_ran():
    assert _exact_verdict("yes", "Is X?", None, {"status": "decided", "verdict": "no"}) == "no"
    assert _exact_verdict("yes", "Is X?", None, {"status": "not_settled", "verdict": None}) is None
    assert _exact_verdict("yes", "Is X?", None, {"status": "error", "verdict": None}) == "yes"
    assert _exact_verdict("yes", "Is X?", None, None) == "yes"


def test_text_agreement_reads_the_answer_lead():
    decided = {"status": "decided", "verdict": "no"}
    assert decision.text_agreement(decided, "No. It did not.") is True
    assert decision.text_agreement(decided, "Yes, it works.") is False
    assert decision.text_agreement(decided, "The trial found no effect.") is None
    assert decision.text_agreement({"status": "not_settled", "verdict": None}, "Yes, it works.") is False


class Replies:
    """A model that answers each request with the next reply in turn."""

    backend = "openai_compat"

    def __init__(self, *replies):
        self.replies = list(replies)
        self.messages = []

    async def call_llm(self, messages, **kwargs):
        self.messages.append(messages)
        return {"content": self.replies.pop(0)}


def _reply(text):
    return json.dumps({"answer": text, "exact_answer": "yes", "evidence_used": ["lit-1"], "insufficient_evidence": False})


def _decided_no(monkeypatch):
    async def fake(query, passages):
        return {"status": "decided", "verdict": "no", "choice": "refutes", "probability": 0.9, "model": "fr-decider"}

    monkeypatch.setattr(decision, "decide_yes_no", fake)


def test_an_answer_that_contradicts_the_decision_is_rewritten_once_and_checked_again(decision_on, monkeypatch):
    """Story S-verdict-3."""
    _decided_no(monkeypatch)
    client = Replies(_reply("Yes. Lithium slowed ALS progression [lit-1]."), _reply("No. Lithium did not slow ALS progression [lit-1]."))
    _, provenance, artifact = asyncio.run(SynthesisAgent(client).synthesize_with_artifact("Is lithium effective for ALS?", _bundle(), benchmark=True))
    assert len(client.messages) == 2
    assert client.messages[1][-2]["role"] == "assistant" and "Begin the answer with 'No'" in client.messages[1][-1]["content"]
    assert artifact.content.startswith("No.") and not artifact.abstained
    assert artifact.decision_check["repair"] == "repaired" and artifact.decision_check["text_agrees"] is True
    assert provenance.unsupported_claims[0]["reason"] == "contradicts_decision"


def test_a_rewrite_that_still_contradicts_the_decision_is_withheld(decision_on, monkeypatch):
    _decided_no(monkeypatch)
    client = Replies(_reply("Yes. Lithium slowed ALS progression [lit-1]."), _reply("Yes, lithium works [lit-1]."))
    _, provenance, artifact = asyncio.run(SynthesisAgent(client).synthesize_with_artifact("Is lithium effective for ALS?", _bundle(), benchmark=True))
    assert artifact.abstained and "contradicted the independent check" in artifact.content
    assert artifact.decision_check["repair"] == "withheld" and artifact.decision_check["text_agrees"] is None
    assert artifact.decision_check["repair_failure"] == "still_contradicts"
    assert [r["repaired"] for r in provenance.unsupported_claims if r["reason"] == "contradicts_decision"] == [False]


@pytest.mark.parametrize(
    "rewrite, failure",
    [
        ("not json", "no_rewrite"),
        (json.dumps({"answer": "Insufficient evidence", "insufficient_evidence": True}), "rewrite_abstained"),
        (_reply("Lithium was studied in ALS [lit-1]."), "no_verdict_stated"),
    ],
)
def test_a_failed_repair_says_why(decision_on, monkeypatch, rewrite, failure):
    _decided_no(monkeypatch)
    client = Replies(_reply("Yes. Lithium slowed ALS progression [lit-1]."), rewrite)
    _, _, artifact = asyncio.run(SynthesisAgent(client).synthesize_with_artifact("Is lithium effective for ALS?", _bundle(), benchmark=True))
    assert artifact.abstained and artifact.decision_check["repair_failure"] == failure


def test_an_agreeing_answer_is_not_asked_twice(decision_on, monkeypatch):
    _decided_no(monkeypatch)
    client = Replies(_reply("No. Lithium did not slow ALS progression [lit-1]."))
    _, _, artifact = asyncio.run(SynthesisAgent(client).synthesize_with_artifact("Is lithium effective for ALS?", _bundle(), benchmark=True))
    assert len(client.messages) == 1 and "repair" not in artifact.decision_check


def test_a_sentence_that_merely_starts_with_no_is_not_a_verdict():
    """Review finding: "No trial compared these doses." counted as a "no" and could get the answer withheld."""
    undecided = {"status": "not_settled", "verdict": None}
    yes = {"status": "decided", "verdict": "yes"}
    assert decision.text_agreement(undecided, "No trial in the passages compared these doses.") is True
    assert decision.text_agreement(yes, "No contraindication prevents use in this group.") is None
    assert decision.text_agreement(yes, "No-one has studied it.") is None
    assert decision.text_agreement(yes, "**No.** The trial found no benefit.") is False
    assert decision.text_agreement(yes, "No — the trial found no benefit.") is False
    assert decision.text_agreement(yes, "Yes") is True


def test_an_unchecked_yes_no_verdict_says_why(decision_on):
    """A patient-specific yes/no question is not sent out, and the page must say its verdict is the local model's."""
    client = Client(_reply("Yes. Continue at a reduced dose [lit-1]."))
    _, _, artifact = asyncio.run(
        SynthesisAgent(client).synthesize_with_artifact("Can she continue lithium?\n\nPatient chart:\neGFR 25", _bundle())
    )
    assert artifact.decision_check == {"status": "not_checked", "reason": "patient_specific", "verdict": None}
    _, _, listed = asyncio.run(SynthesisAgent(Client(_reply("Lithium [lit-1]."))).synthesize_with_artifact("List the uses of lithium.", _bundle()))
    assert listed.decision_check is None


def test_with_the_check_off_a_general_yes_no_verdict_says_so():
    client = Client(_reply("Yes. Lithium slowed ALS progression [lit-1]."))
    _, _, artifact = asyncio.run(SynthesisAgent(client).synthesize_with_artifact("Is lithium effective for ALS?", _bundle()))
    assert artifact.decision_check["status"] == "not_checked" and artifact.decision_check["reason"] == "check_off"
