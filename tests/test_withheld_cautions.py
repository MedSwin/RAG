"""A withheld answer repeats no caution from passages the gate judged too weak to use."""

import pytest

from app.medswin.abstain import insufficient_answer
from app.schemas.enums import PolicyAction, SourceType
from app.schemas.evidence import CandidatePassage, ContradictionPair, PolicyDecision


def _passage(chunk_id, score):
    return CandidatePassage(
        chunk_id=chunk_id, doc_id=chunk_id, source_type=SourceType.LIT, text="Avoid aspirin after bleeding.", calibrated_score=score
    )


def _answer(severity, scores):
    pair = ContradictionPair(
        chunk_id_a="a", chunk_id_b="b", facet="guideline_concordance", severity=severity,
        reason="Incompatible support and caution for the same intervention.",
    )
    decision = PolicyDecision(
        passed=False, action=PolicyAction.INSUFFICIENT_EVIDENCE, reason="No passage reaches the inclusion threshold 0.55.",
        contradictions=[pair],
    )
    return insufficient_answer("Is aspirin effective?", decision, passages=[_passage("a", scores[0]), _passage("b", scores[1])])


@pytest.mark.parametrize("severity", ["medium", "low"])
def test_a_conflict_between_unusable_passages_is_not_reported(severity):
    text = _answer(severity, (0.01, 0.02)).lower()
    assert "unresolved caution" not in text and "paired evidence" not in text


def test_a_conflict_that_involves_a_usable_passage_is_still_reported():
    assert "unresolved caution" in _answer("medium", (0.9, 0.02)).lower()
