import asyncio
import json

from app.agents.premise import check_premise, guidance_line, is_yes_no_question, locate_quote
from app.agents.synthesis import SynthesisAgent, _exact_with_premise
from app.schemas.enums import SourceType
from app.schemas.evidence import CandidatePassage, EvidenceBundle
from app.services.prompts import premise as premise_prompt

PASSAGE = "Lithium did not slow disease progression in a randomised trial of 214 patients with ALS."


class Client:
    backend = "openai_compat"

    def __init__(self, replies):
        self.replies = list(replies)
        self.messages = []

    async def call_llm(self, messages, **kwargs):
        self.messages.append((messages, kwargs))
        return {"content": self.replies.pop(0)}


def _premise(stance="refutes", quote=PASSAGE, chunk_id="lit-1"):
    return json.dumps({"claim": "Lithium is effective for ALS", "quote": quote, "chunk_id": chunk_id, "stance": stance})


def test_only_yes_no_questions_get_the_check():
    assert is_yes_no_question("Is lithium effective for ALS?")
    assert not is_yes_no_question("Which drugs treat ALS?")


def test_quote_is_found_with_small_copying_slips_and_credited_to_the_right_passage():
    passages = [("lit-0", "Unrelated text about riluzole."), ("lit-1", PASSAGE)]
    slipped = "Lithium did not slow the disease progression in a randomised trial of 214 patients"
    assert locate_quote(slipped, passages, preferred="lit-0") == "lit-1"
    assert locate_quote("Lithium cured every patient within a week of starting", passages) is None
    assert locate_quote("Lithium", passages) is None


def test_a_quote_not_in_the_evidence_is_not_used():
    client = Client([_premise(quote="Lithium cured every patient within a week of starting")])
    check = asyncio.run(check_premise(client, "Is lithium effective for ALS?", PASSAGE, [("lit-1", PASSAGE)]))
    assert check["status"] == "unverified_quote"
    assert guidance_line(check) == ""


def test_an_unusable_reply_fails_open():
    check = asyncio.run(check_premise(Client(["not json"]), "Is X?", PASSAGE, [("lit-1", PASSAGE)]))
    assert check["status"] in {"invalid", "error"}
    assert guidance_line(check) == ""


def test_a_verified_refutation_reaches_the_answer_prompt_and_the_artifact(monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "PREMISE_CHECK_ENABLED", True)
    answer = json.dumps({"answer": "No. Lithium did not slow ALS progression [lit-1].", "evidence_used": [{"chunk_id": "lit-1", "use": "refutes"}], "uncertainty": "", "contraindications_risks": [], "next_steps": [], "insufficient_evidence": False})
    client = Client([_premise(), answer])
    bundle = EvidenceBundle(passages=[CandidatePassage(chunk_id="lit-1", doc_id="d", source_type=SourceType.LIT, text=PASSAGE)], total_tokens=5, cpg_count=0, emr_count=0, lit_count=1)
    _, _, artifact = asyncio.run(SynthesisAgent(client).synthesize_with_artifact("Is lithium effective for ALS?", bundle))
    assert client.messages[0][1]["json_schema"] is premise_prompt.SCHEMA
    synthesis_prompt = client.messages[1][0][-1]["content"]
    assert "does not support the claim" in synthesis_prompt
    assert "[lit-1]" in synthesis_prompt
    assert artifact.premise_check["status"] == "quote_verified"
    assert artifact.premise_check["stance"] == "refutes"


def test_the_benchmark_verdict_falls_back_to_the_verified_stance_only_when_missing():
    verified = {"status": "quote_verified", "stance": "refutes"}
    assert _exact_with_premise("lithium", "Is lithium effective for ALS?", verified) == "no"
    assert _exact_with_premise("yes", "Is lithium effective for ALS?", verified) == "yes"
    assert _exact_with_premise("lithium", "Is lithium effective for ALS?", {"status": "unverified_quote", "stance": "refutes"}) == "lithium"


def test_a_quote_that_drops_or_adds_a_negation_is_not_found():
    passages = [("lit-1", PASSAGE)]
    assert locate_quote("Lithium did slow disease progression in a randomised trial", passages) is None
    assert locate_quote("Lithium didn't slow disease progression in a randomised trial", passages) == "lit-1"


def test_words_stitched_from_across_a_passage_are_not_a_quote():
    passages = [("lit-1", PASSAGE)]
    assert locate_quote("patients with ALS slow disease progression lithium trial randomised", passages) is None


def test_list_questions_do_not_get_the_premise_check():
    assert not is_yes_no_question("Can you list the drugs used for ALS?")
    assert is_yes_no_question("Are there any trials of stem cells in multiple sclerosis?")
    assert is_yes_no_question("Are statins effective after stroke?")


def test_a_yes_no_question_with_a_lead_in_gets_the_check():
    assert is_yes_no_question("A 45 year old woman asks: does vitamin D reduce fracture risk?")
    assert is_yes_no_question("For my patient, is lithium effective for ALS?")
    assert is_yes_no_question("Given that the trial was small: are statins indicated after stroke?")


def test_a_lead_in_does_not_make_a_what_which_how_or_list_question_yes_no():
    assert not is_yes_no_question("For ALS, which drugs, if any, are effective?")
    assert not is_yes_no_question("A 45 year old woman asks: what drug should she take?")
    assert not is_yes_no_question("For my patient, how should the dose be adjusted?")
    assert not is_yes_no_question("For my patient, can you list the drugs used for ALS?")
    assert not is_yes_no_question("Question 3: list the trials of stem cells in MS.")
