"""What a clinician reads when an answer is withheld, and what a later turn carries forward."""

from app.agents.synthesis import UNGROUNDED_ANSWER
from app.medswin.abstain import insufficient_answer
from app.medswin.orchestrator import with_prior_turns
from app.schemas.enums import SourceType
from app.schemas.evidence import CandidatePassage, PolicyDecision
from app.schemas.facets import FacetCoverage

DECISION = PolicyDecision(passed=False, action="insufficient_evidence", reason="thin")
RECORD = "information from the patient's record"


def _passage(source):
    return CandidatePassage(chunk_id="c1", doc_id="d1", source_type=source, text="The patient takes warfarin.")


def test_a_refused_follow_up_repeats_only_the_follow_up():
    query = with_prior_turns("And what about her kidneys?", [("What anticoagulant is preferred?", "Apixaban.")])
    text = insufficient_answer(query, DECISION)
    assert "for the query: And what about her kidneys?." in text
    assert "Earlier in this conversation" not in text
    assert "Apixaban" not in text


def test_the_patient_record_is_not_claimed_without_a_chart_passage():
    found = [FacetCoverage(facet="patient_applicability", status="satisfied")]
    text = insufficient_answer("Which anticoagulant?", DECISION, found, [_passage(SourceType.CPG)])
    assert RECORD not in text
    assert "Evidence found: none confirmed." in text


def test_the_patient_record_is_named_when_a_chart_passage_was_read():
    found = [FacetCoverage(facet="patient_applicability", status="satisfied")]
    text = insufficient_answer("Which anticoagulant?", DECISION, found, [_passage(SourceType.EMR)])
    assert f"Evidence found: {RECORD}." in text


def test_a_refusal_is_not_carried_into_the_next_turn():
    refusal = insufficient_answer("What anticoagulant is preferred?", DECISION)
    carried = with_prior_turns("And her kidneys?", [("What anticoagulant is preferred?", refusal)])
    assert "Clinician: What anticoagulant is preferred?" in carried
    assert "insufficient" not in carried
    assert carried.endswith("Follow-up: And her kidneys?")


def test_an_answer_with_every_sentence_removed_is_not_carried_forward():
    carried = with_prior_turns("And her kidneys?", [("Which anticoagulant?", UNGROUNDED_ANSWER)])
    assert "withheld" not in carried


def test_an_answered_turn_is_still_carried_forward():
    carried = with_prior_turns("And her kidneys?", [("Which anticoagulant?", "Apixaban is preferred.")])
    assert "Answer: Apixaban is preferred." in carried
