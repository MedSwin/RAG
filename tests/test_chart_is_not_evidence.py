"""A patient's own chart is the subject of the question, not a source that argues with the guidance.

Live probe, 2026-12-31: with a patient attached, the full pipeline refused "Should this patient switch
from warfarin to apixaban?" because a specialist agent labelled the chart passage a safety warning. The
chart then "conflicted" with the guideline, and with its own summary.
"""
from app.medswin.ledger import PATIENT_CHART_ID, chart_contradictions, detect_contradictions
from app.schemas.enums import EvidencePolarity, SourceType
from app.schemas.evidence import EvidenceClaim, EvidenceGrade, EvidenceLedgerEntry

CHART = "Current medications: warfarin, metformin, perindopril. Do not combine warfarin with aspirin: bleeding risk."


def _entry(chunk_id, source_type, facet, text, polarity, grade=0.95):
    claim = EvidenceClaim(claim=text, facet=facet, polarity=polarity, confidence=0.9, chunk_id=chunk_id)
    return EvidenceLedgerEntry(
        chunk_id=chunk_id, doc_id=chunk_id, source_type=source_type, facets=[facet], claims=[claim],
        text=text, calibrated_relevance=0.9, evidence_grade=EvidenceGrade(score=grade),
    )


def _guideline():
    return _entry("g1", SourceType.CPG, "guideline_concordance",
                  "Apixaban is recommended over warfarin for atrial fibrillation.", EvidencePolarity.SUPPORTS)


def _flagged_chart(chunk_id="chart-note"):
    return _entry(chunk_id, SourceType.EMR, "safety_contraindications", CHART, EvidencePolarity.SAFETY, grade=0.85)


def test_a_warning_an_agent_found_in_the_chart_is_a_caution_not_a_refusal() -> None:
    pairs = detect_contradictions([_guideline(), _flagged_chart()])
    assert pairs
    assert {pair.severity for pair in pairs} <= {"medium", "low"}


def test_the_chart_does_not_conflict_with_its_own_summary_or_another_part_of_itself() -> None:
    summary = _entry(PATIENT_CHART_ID, SourceType.EMR, "patient_applicability", CHART, EvidencePolarity.SUPPORTS, grade=0.0)
    assert detect_contradictions([summary, _flagged_chart()]) == []
    assert chart_contradictions(CHART, [summary, _flagged_chart(), _flagged_chart("chart-note-2")]) == []


def test_a_guideline_warning_about_a_drug_on_the_chart_still_counts_in_full() -> None:
    warning = _entry("s1", SourceType.SAFETY, "safety_contraindications",
                     "Warfarin is contraindicated with active bleeding.", EvidencePolarity.SAFETY)
    order = _entry("chart-note", SourceType.EMR, "patient_applicability",
                   "Continue warfarin.", EvidencePolarity.SUPPORTS, grade=0.85)
    assert "high" in {pair.severity for pair in detect_contradictions([order, warning])}


def test_a_chart_caution_still_counts_against_a_guideline_recommendation() -> None:
    pairs = chart_contradictions("Avoid apixaban: previous major bleeding on apixaban.", [_guideline()])
    assert "high" in {pair.severity for pair in pairs}


def test_a_warning_in_another_chart_note_still_shows_against_an_order() -> None:
    order = _entry("chart-order", SourceType.EMR, "patient_applicability",
                   "Plan: continue apixaban 5 mg twice daily.", EvidencePolarity.SUPPORTS)
    bleed = _entry("chart-bleed", SourceType.EMR, "safety_contraindications",
                   "Discharge summary 2025: major GI bleed on apixaban, transfused 4 units.", EvidencePolarity.SAFETY)
    assert {pair.severity for pair in detect_contradictions([order, bleed])} == {"medium"}


def test_a_warning_in_a_note_the_summary_line_did_not_come_from_still_shows() -> None:
    old = _entry("chart-old", SourceType.EMR, "safety_contraindications",
                 "Previous anaphylaxis to apixaban in 2025.", EvidencePolarity.SAFETY)
    assert {pair.severity for pair in chart_contradictions("Plan: switch to apixaban today.", [old])} == {"medium"}
