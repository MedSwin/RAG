"""Answer sentences must not name doses or drugs that the shown evidence lacks."""

from app.agents.synthesis import UNGROUNDED_ANSWER, SynthesisAgent
from app.safety.grounding import ground_answer, split_sentences


def test_a_digit_in_the_answer_matches_the_same_number_spelled_out_in_the_evidence():
    grounded, report = ground_answer(
        {"answer": "Mortality at 30 days was lower."},
        ["Mortality at thirty days was lower in the treated group."],
    )
    assert grounded["answer"] == "Mortality at 30 days was lower."
    assert report.removed == []
from app.schemas.enums import SourceType
from app.schemas.evidence import CandidatePassage, EvidenceBundle

import pytest


def test_a_dose_the_evidence_never_states_is_removed():
    # Live MedSwin 7B output on 9 December 2026 for a tecovirimat question.
    data = {"answer": "The recommended dose of tecovirimat for Zika virus is 60 mg/kg/day."}
    grounded, report = ground_answer(data, ["Tecovirimat is an antiviral approved for smallpox."], ["What dose of tecovirimat for Zika?"])
    assert grounded["answer"] == ""
    assert report.removed[0]["numbers"] == ["60"]


def test_a_range_and_its_units_stay_when_the_evidence_states_them():
    evidence = ["Metformin: reduce the dose when eGFR is 30-45 mL/min and stop it below 30 mL/min."]
    data = {"answer": "Reduce metformin at eGFR 30-45 mL/min [cpg-1]. Stop below 30 mL/min [cpg-1]."}
    grounded, report = ground_answer(data, evidence)
    assert grounded["answer"] == data["answer"]
    assert report.removed == []


def test_a_chunk_id_number_is_not_a_quantity():
    grounded, report = ground_answer({"answer": "Warfarin is preferred [safety-2]."}, ["Use warfarin with mechanical valves."])
    assert report.removed == []


def test_a_drug_the_evidence_never_names_is_removed():
    data = {"answer": "Apixaban is preferred. Rivaroxaban is an alternative."}
    grounded, report = ground_answer(data, ["Apixaban is recommended in non-valvular AF."])
    assert grounded["answer"] == "Apixaban is preferred."
    assert report.removed[0]["drugs"] == ["rivaroxaban"]


def test_the_question_counts_as_context():
    grounded, report = ground_answer({"answer": "Continue lisinopril 10 mg."}, ["ACE inhibitors are first line."], ["Patient takes lisinopril 10 mg daily."])
    assert report.removed == []


def test_list_fields_are_checked_item_by_item():
    data = {"answer": "Give calcium gluconate.", "next_steps": ["Repeat ECG.", "Give 50 mL of 50% dextrose."]}
    evidence = ["Give IV calcium gluconate 10% 30 mL, then insulin with dextrose."]
    grounded, report = ground_answer(data, evidence)
    assert grounded["next_steps"] == ["Repeat ECG."]
    assert report.removed[0]["field"] == "next_steps"


def test_sentence_split_keeps_decimals():
    assert split_sentences("Give 2.5 mg. Then review.") == ["Give 2.5 mg.", "Then review."]


class _Client:
    backend = "openai_compat"

    def __init__(self, content):
        self.content = content

    async def call_llm(self, messages, json_schema=None, **kwargs):
        return {"content": self.content}


def _bundle(text):
    return EvidenceBundle(
        passages=[CandidatePassage(chunk_id="lit-7", doc_id="d", source_type=SourceType.LIT, text=text)],
        total_tokens=10, cpg_count=0, emr_count=0, lit_count=1,
    )


@pytest.mark.asyncio
async def test_synthesis_withholds_an_answer_with_no_grounded_sentence():
    agent = SynthesisAgent(_Client('{"answer": "Give tecovirimat 60 mg/kg/day.", "evidence_used": [{"chunk_id": "lit-7", "use": "dose"}], "uncertainty": "low", "contraindications_risks": [], "next_steps": [], "insufficient_evidence": false}'))
    rendered, provenance, artifact = await agent.synthesize_with_artifact("Tecovirimat dose for Zika?", _bundle("Tecovirimat is approved for smallpox."))
    assert artifact.abstained is True
    assert artifact.content == UNGROUNDED_ANSWER
    assert provenance.unsupported_claims[0]["numbers"] == ["60"]


@pytest.mark.asyncio
async def test_an_ungrounded_answer_is_still_withheld_when_the_model_marks_evidence_insufficient():
    agent = SynthesisAgent(_Client(
        '{"answer": "Give tecovirimat 60 mg/kg/day.", "evidence_used": [{"chunk_id": "lit-7", "use": "dose"}], '
        '"uncertainty": "low", "contraindications_risks": [], "next_steps": [], "insufficient_evidence": true}'
    ))
    rendered, provenance, artifact = await agent.synthesize_with_artifact(
        "Tecovirimat dose for Zika?", _bundle("Tecovirimat is approved for smallpox.")
    )
    assert artifact.abstained is True
    assert artifact.content == UNGROUNDED_ANSWER
    assert provenance.unsupported_claims[0]["numbers"] == ["60"]


@pytest.mark.asyncio
async def test_a_grounded_answer_is_kept_when_the_model_marks_evidence_insufficient():
    agent = SynthesisAgent(_Client(
        '{"answer": "Tecovirimat is approved for smallpox [lit-7].", "evidence_used": [{"chunk_id": "lit-7", "use": "approval"}], '
        '"uncertainty": "low", "contraindications_risks": [], "next_steps": [], "insufficient_evidence": true}'
    ))
    rendered, provenance, artifact = await agent.synthesize_with_artifact(
        "Tecovirimat use?", _bundle("Tecovirimat is approved for smallpox.")
    )
    assert artifact.abstained is False
    assert "approved for smallpox" in rendered
    assert provenance.unsupported_claims == []


@pytest.mark.asyncio
async def test_synthesis_keeps_a_grounded_answer_unchanged():
    agent = SynthesisAgent(_Client('{"answer": "Tecovirimat is approved for smallpox [lit-7].", "evidence_used": [{"chunk_id": "lit-7", "use": "approval"}], "uncertainty": "low", "contraindications_risks": [], "next_steps": [], "insufficient_evidence": false}'))
    rendered, provenance, artifact = await agent.synthesize_with_artifact("Tecovirimat use?", _bundle("Tecovirimat is approved for smallpox."))
    assert artifact.abstained is False
    assert provenance.unsupported_claims == []
    assert "approved for smallpox" in rendered


def test_verify_answer_drops_sentences_the_verifier_rejects():
    from app.safety.grounding import verify_answer

    data = {
        "answer": "Endostatin is an antiangiogenic factor. Endostatin promotes new blood vessel formation. Consult a clinician.",
        "contraindications_risks": ["Apixaban is contraindicated in all patients over 70."],
    }
    table = {
        "Endostatin is an antiangiogenic factor.": 0.97,
        "Endostatin promotes new blood vessel formation.": 0.03,
        "Apixaban is contraindicated in all patients over 70.": 0.04,
    }

    def scorer(evidence, claims):
        assert "Consult a clinician." not in claims
        return [table[c] for c in claims]

    out, removed = verify_answer(data, ["Endostatin is antiangiogenic."], scorer, 0.5)
    assert out["answer"] == "Endostatin is an antiangiogenic factor. Consult a clinician."
    assert out["contraindications_risks"] == []
    assert {r["field"] for r in removed} == {"answer", "contraindications_risks"}
    assert all(r["reason"] == "claim_verifier" for r in removed)


def test_verify_answer_keeps_everything_when_the_verifier_is_unavailable():
    from app.safety.grounding import verify_answer

    data = {"answer": "Endostatin is an antiangiogenic factor in tumours."}
    out, removed = verify_answer(data, ["text"], lambda e, c: None, 0.5)
    assert out == data and removed == []


def test_chunk_id_suffixes_and_list_enumerators_are_not_quantities():
    from app.safety.grounding import GroundingChecker

    checker = GroundingChecker(["m6A affects splicing and transport of mRNA."], ["What does m6A affect?"])
    numbers, _ = checker.unsupported("Evidence from bioasq-23146897#0 shows (1) splicing, (2) transport and 3) stability.")
    assert numbers == []
    numbers, _ = checker.unsupported("The dose is 45 mg.")
    assert numbers == ["45"]


@pytest.mark.asyncio
async def test_each_kept_sentence_names_the_passage_that_supports_it(monkeypatch):
    """Story S-basis-3: the claim check's match is returned, not discarded."""
    from app.agents import synthesis
    from app.core.config import settings

    class Verifier:
        def support_and_sources(self, texts, claims):
            # Both claims are supported by passage 0 (lit-7).
            return [0.9 for _ in claims], [(0, 0.9) for _ in claims]

    monkeypatch.setattr(settings, "CLAIM_VERIFIER_ENABLED", True)
    monkeypatch.setattr(synthesis, "get_verifier", lambda: Verifier())
    agent = SynthesisAgent(_Client('{"answer": "Tecovirimat is approved for smallpox.", "evidence_used": [], "uncertainty": "low", "contraindications_risks": [], "next_steps": [], "insufficient_evidence": false}'))
    rendered, provenance, artifact = await agent.synthesize_with_artifact("Tecovirimat use?", _bundle("Tecovirimat is approved for smallpox."))
    assert artifact.sentence_support == [
        {"sentence": "Tecovirimat is approved for smallpox.", "chunk_id": "lit-7", "support": 0.9}
    ]
    assert artifact.content.startswith("Tecovirimat is approved")


@pytest.mark.asyncio
async def test_no_sentence_support_when_the_verifier_is_off():
    agent = SynthesisAgent(_Client('{"answer": "Tecovirimat is approved for smallpox [lit-7].", "evidence_used": [{"chunk_id": "lit-7", "use": "approval"}], "uncertainty": "low", "contraindications_risks": [], "next_steps": [], "insufficient_evidence": false}'))
    rendered, provenance, artifact = await agent.synthesize_with_artifact("Tecovirimat use?", _bundle("Tecovirimat is approved for smallpox."))
    assert artifact.sentence_support is None


def test_a_drug_class_named_in_the_answer_is_kept_when_the_evidence_names_a_member():
    # PAR-12: "NSAIDs" is a class, not a drug the evidence must name. Ibuprofen is a member.
    grounded, report = ground_answer({"answer": "Avoid NSAIDs with warfarin."}, ["Ibuprofen with warfarin increases bleeding risk."])
    assert grounded["answer"] == "Avoid NSAIDs with warfarin."
    assert report.removed == []


def test_a_drug_class_is_kept_whatever_the_evidence_calls_it():
    evidence = ["Atorvastatin lowers LDL cholesterol.", "Fluconazole inhibits CYP3A4."]
    data = {"answer": "Consider a statin for this patient. Avoid azole antifungals with this regimen."}
    grounded, report = ground_answer(data, evidence)
    assert grounded["answer"] == data["answer"]
    assert report.removed == []


def test_a_specific_drug_next_to_a_class_is_still_removed():
    # The class stays; the specific drug the evidence never names does not.
    grounded, report = ground_answer({"answer": "Avoid NSAIDs and rivaroxaban with warfarin."}, ["Ibuprofen with warfarin increases bleeding risk."])
    assert grounded["answer"] == ""
    assert report.removed[0]["drugs"] == ["rivaroxaban"]


def test_a_number_beside_a_drug_class_is_still_removed():
    grounded, report = ground_answer({"answer": "Avoid NSAIDs with warfarin for 7 days."}, ["Ibuprofen with warfarin increases bleeding risk."])
    assert grounded["answer"] == ""
    assert report.removed[0]["numbers"] == ["7"]
