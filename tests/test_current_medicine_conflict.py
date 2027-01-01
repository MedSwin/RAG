"""A medicine the patient is on, against a safety warning, is answered with a caution (owner, 2027-01-02)."""

from app.medswin.ledger import PATIENT_CHART_ID, caution_current_medicine, chart_contradictions, detect_contradictions
from app.medswin.orchestrator import chart_conflict_lines
from app.schemas.enums import EvidencePolarity, SourceType
from app.schemas.evidence import ContradictionPair
from app.schemas.evidence import EvidenceClaim, EvidenceGrade, EvidenceLedgerEntry

CHART = "29-year-old woman, 11 weeks pregnant. Current medications: ramipril."
WARNING = "Ramipril is contraindicated in pregnancy."


def _entry(chunk_id, source_type, facet, text, polarity):
    claim = EvidenceClaim(claim=text, facet=facet, polarity=polarity, confidence=0.9, chunk_id=chunk_id)
    return EvidenceLedgerEntry(
        chunk_id=chunk_id, doc_id=chunk_id, source_type=source_type, facets=[facet], claims=[claim],
        text=text, calibrated_relevance=0.9, evidence_grade=EvidenceGrade(score=0.95),
    )


def _warning():
    return _entry("bp", SourceType.SAFETY, "safety_contraindications", WARNING, EvidencePolarity.SAFETY)


def test_a_current_medicine_against_a_warning_becomes_a_named_caution():
    ledger = [_warning()]
    pairs = chart_contradictions(CHART, ledger)
    assert "high" in {pair.severity for pair in pairs}

    cautioned = caution_current_medicine(CHART, ledger, pairs)

    assert {pair.severity for pair in cautioned} == {"medium"}
    assert {pair.current_medicine for pair in cautioned} == {"ramipril"}
    assert chart_conflict_lines(cautioned) == [
        "Chart conflict: the chart lists ramipril as a current medicine, and the evidence raises a conflict or "
        "caution about it. Check the cited evidence before it is continued."
    ]


def test_the_chart_passage_on_the_other_side_is_read_the_same_way():
    order = _entry("chart-note", SourceType.EMR, "safety_contraindications", CHART, EvidencePolarity.SUPPORTS)
    ledger = [order, _warning()]
    pair = ContradictionPair(
        facet="safety_contraindications", chunk_id_a="chart-note", chunk_id_b="bp", severity="high",
        reason="Same-drug safety warning conflicts with this recommendation for ramipril.",
    )
    assert caution_current_medicine(CHART, ledger, [pair])[0].current_medicine == "ramipril"


def test_other_high_conflicts_still_withhold():
    def high(a, b, reason):
        return ContradictionPair(facet="safety_contraindications", chunk_id_a=a, chunk_id_b=b, severity="high", reason=reason)

    pairs = [
        # Two sources disagree: no chart on either side.
        high("guideline", "bp", "Same-drug safety warning conflicts with this recommendation for ramipril."),
        # A drug the chart does not list as current.
        high(PATIENT_CHART_ID, "bp", "Chart recommendation: start apixaban | Same-drug safety warning conflicts with this recommendation for apixaban."),
        # The chart is the side that warns.
        high("guideline", PATIENT_CHART_ID, "Chart caution: avoid ramipril | Same-drug safety warning conflicts with this recommendation for ramipril."),
    ]
    assert caution_current_medicine(CHART, [_warning()], pairs) == pairs
    assert chart_conflict_lines(pairs) == []


def test_detected_pairs_without_a_chart_are_untouched():
    ledger = [_warning()]
    assert caution_current_medicine(CHART, ledger, detect_contradictions(ledger)) == []
