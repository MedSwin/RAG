from types import SimpleNamespace as NS

from app.medswin.basis import build_basis
from app.medswin.topical import LITERATURE_CAVEAT
from app.schemas.enums import SourceType
from app.schemas.evidence import CandidatePassage


def _p(cid, text, source=SourceType.LIT):
    return CandidatePassage(chunk_id=cid, doc_id=cid.split("#")[0], source_type=source, text=text, calibrated_score=0.91)


def _resp(answer="Yes.", abstained=False, passed=True, cited=("a#0",), degraded=None, reason="r"):
    return NS(
        answer=answer,
        answer_artifact=NS(abstained=abstained),
        policy_decision=NS(passed=passed, reason=reason),
        answer_provenance=NS(cited_chunk_ids=list(cited), statements=[{}, {}], unsupported_claims=[{}]),
        evidence_bundle=NS(passages=[_p("a#0", "Endostatin is an antiangiogenic fragment of collagen XVIII."), _p("b#0", "unrelated")]),
        degraded_mode=degraded or {},
    )


def test_basis_lists_only_cited_evidence_with_the_terms_that_matched():
    basis = build_basis(_resp(), "Is endostatin a proangiogenic factor?")
    assert [e["chunk_id"] for e in basis["evidence"]] == ["a#0"]
    assert "endostatin" in basis["evidence"][0]["why_cited"]
    assert basis["decision"] == "answered"
    assert basis["claim_support"] == {"statements_linked": 2, "sentences_removed_as_unsupported": 1}


def test_basis_states_when_no_guideline_or_safety_source_exists():
    basis = build_basis(_resp(), "q")
    assert "No guideline or drug-safety source supports this answer." in basis["limitations"]


def test_basis_marks_caveat_and_withheld_states():
    assert build_basis(_resp(answer=LITERATURE_CAVEAT + "\n\nYes."), "q")["decision"] == "answered_with_caveat"
    withheld = build_basis(_resp(abstained=True, passed=False, reason="Evidence remains insufficient."), "q")
    assert withheld["decision"] == "withheld" and withheld["reason"] == "Evidence remains insufficient."


def test_basis_turns_degraded_flags_into_plain_text():
    basis = build_basis(_resp(degraded={"grounding": True, "calibration": False}), "q")
    assert "Sentences were removed because they were not supported by the shown evidence." in basis["limitations"]
    assert not any("uncalibrated" in x for x in basis["limitations"])


def test_basis_says_when_the_claim_verifier_did_not_run():
    basis = build_basis(_resp(degraded={"unverified": True}), "q")
    assert "The claim verifier could not run, so sentences were not checked against the evidence." in basis["limitations"]


def test_the_chart_counts_as_used_only_when_chart_text_was_found():
    """UI audit F7: a mistyped patient ID gave a general answer that read as patient-specific."""
    plain = build_basis(_resp(), "q", patient_requested=True)
    assert plain["inputs"]["patient_requested"] is True
    assert plain["inputs"]["patient_chart_used"] is False

    found = _resp()
    found.medication_safety = {"chart_passages": 3}
    assert build_basis(found, "q", patient_requested=True)["inputs"]["patient_chart_used"] is True
    assert build_basis(found, "q")["inputs"]["patient_chart_used"] is False


def test_a_chart_passage_in_the_evidence_counts_as_used():
    resp = _resp(cited=("emr#0",))
    resp.evidence_bundle.passages.append(_p("emr#0", "eGFR 38 on 1 December", source=SourceType.EMR))
    assert build_basis(resp, "q", patient_requested=True)["inputs"]["patient_chart_used"] is True
