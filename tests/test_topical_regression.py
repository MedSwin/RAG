"""Regression eval for the topical gate on stored retrievals (100 BioASQ questions, reranked).

The fixture holds each question's reranked passages. Sensitivity is the share the gate accepts for
its own question. Specificity pairs the same passages with a different question: an on-topic gate
must reject nearly all of those. A change to the threshold, the stemming or the weighting that
trades one for the other fails here instead of in a live run.
"""

import json
from pathlib import Path

from app.medswin.topical import topical_coverage, topical_facet
from app.schemas.enums import SourceType
from app.schemas.evidence import CandidatePassage

ROWS = json.loads((Path(__file__).parent / "fixtures" / "topical_retrievals.json").read_text())["answerable"]


def _passages(row):
    return [
        CandidatePassage(
            chunk_id=f"{p['doc_id']}#{i}", doc_id=p["doc_id"], source_type=SourceType.LIT, text=p["text"], calibrated_score=p["score"]
        )
        for i, p in enumerate(row["passages"])
    ]


def _accepts(query, passages):
    return topical_coverage(topical_facet(query, 0.40), passages, 0.55).status == "satisfied"


def test_the_gate_accepts_most_questions_for_their_own_evidence():
    accepted = sum(_accepts(r["query"], _passages(r)) for r in ROWS)
    assert accepted / len(ROWS) >= 0.60, accepted


def test_the_gate_rejects_evidence_retrieved_for_a_different_question():
    wrong = 0
    total = 0
    for i, row in enumerate(ROWS):
        other = ROWS[(i + 37) % len(ROWS)]
        total += 1
        wrong += _accepts(other["query"], _passages(row))
    assert wrong / total <= 0.05, wrong
