from app.agents.base import parse_claims
from app.medswin.ledger import build_retrieval_ledger
from app.schemas.enums import SourceType
from app.schemas.evidence import CandidatePassage
from app.scoring.fusion import compute_fusion_scores
from app.services.medswin.governance import build_citation


def _passage(**scores) -> CandidatePassage:
    return CandidatePassage(
        chunk_id=scores.pop("chunk_id", "c1"),
        doc_id="d1",
        source_type=SourceType.CPG,
        text="Guideline recommendation supports treatment.",
        section="Recommendations",
        **scores,
    )


def test_fusion_keeps_a_zero_calibrated_score_below_a_modest_score():
    zero = _passage(chunk_id="zero", calibrated_score=0.0, rerank_score=0.95, dense_score=0.2)
    modest = _passage(chunk_id="modest", calibrated_score=0.40, rerank_score=0.40, dense_score=0.2)
    scored = compute_fusion_scores([zero, modest])
    assert scored[0].chunk_id == "modest"


def test_ledger_and_citation_keep_a_zero_calibrated_score():
    passage = _passage(calibrated_score=0.0, rerank_score=0.9, fusion_score=0.9)
    entry = build_retrieval_ledger([passage], [])[0]
    assert entry.calibrated_relevance == 0.0
    assert build_citation(passage)["calibrated_relevance"] == 0.0


def test_a_later_zero_calibration_does_not_erase_a_stronger_earlier_score():
    from app.medswin.orchestrator import merge_candidate_scores

    existing = _passage(calibrated_score=0.8, rerank_score=0.8, dense_score=0.4)
    incoming = _passage(calibrated_score=0.0, rerank_score=0.0)
    merge_candidate_scores(existing, incoming)
    assert existing.calibrated_score == 0.8
    assert existing.rerank_score == 0.8
    assert existing.dense_score == 0.4


def test_packing_keeps_a_named_passage_below_inclusion_when_another_hit_is_strong():
    from app.scoring.utility import select_bundle

    strong = _passage(chunk_id="unnamed", calibrated_score=0.90, rerank_score=0.90, fusion_score=0.90)
    strong.text = "Anticoagulation reduces stroke in atrial fibrillation."
    named = _passage(chunk_id="named", calibrated_score=0.50, rerank_score=0.50, fusion_score=0.50)
    named.text = "Apixaban is used in atrial fibrillation."
    selected = select_bundle([strong, named])
    assert {p.chunk_id for p in selected} >= {"unnamed", "named"}


def test_a_later_weaker_rerank_keeps_a_passage_that_already_cleared_inclusion():
    from app.medswin.orchestrator import merge_candidate_scores
    from app.scoring.utility import select_bundle

    existing = _passage(chunk_id="philadelphia", calibrated_score=0.70, rerank_score=0.70, fusion_score=0.70)
    incoming = _passage(chunk_id="philadelphia", calibrated_score=0.48, rerank_score=0.48, fusion_score=0.48)
    merge_candidate_scores(existing, incoming)
    selected = select_bundle([existing])
    assert existing.calibrated_score == 0.70
    assert [p.chunk_id for p in selected] == ["philadelphia"]


def test_a_later_stronger_rerank_updates_the_score():
    from app.medswin.orchestrator import merge_candidate_scores

    existing = _passage(calibrated_score=0.40, rerank_score=0.40)
    incoming = _passage(calibrated_score=0.72, rerank_score=0.72)
    merge_candidate_scores(existing, incoming)
    assert existing.calibrated_score == 0.72
    assert existing.rerank_score == 0.72


def test_a_zero_claim_confidence_stays_zero():
    passage = _passage(calibrated_score=0.0, rerank_score=0.9)
    batch = parse_claims(
        "safety",
        {"claims": [{"facet": "safety", "claim": "Avoid this dose.", "chunk_id": "c1", "polarity": "safety", "confidence": 0}]},
        [passage],
    )
    assert batch.claims[0].confidence == 0.0
    assert batch.claims[0].calibrated_relevance == 0.0


def test_malformed_claim_confidence_and_synthesis_fields_do_not_crash():
    from app.agents.synthesis import SynthesisAgent
    from app.schemas.evidence import EvidenceBundle

    passage = _passage(calibrated_score=0.72, rerank_score=0.8)
    batch = parse_claims(
        "guideline",
        {
            "claims": [
                {"facet": "guideline", "claim": "First", "chunk_id": "c1", "polarity": "supports", "confidence": "high"},
                {"facet": "guideline", "claim": "Second", "chunk_id": "c1", "polarity": "Supports", "confidence": 1.8},
                {"facet": "guideline", "claim": "Third", "chunk_id": "c1", "polarity": "supports", "confidence": -0.3},
                # Agentic audit M2: a missing or unknown polarity is dropped, not read as support.
                {"facet": "guideline", "claim": "Fourth", "chunk_id": "c1", "confidence": 0.9},
                {"facet": "guideline", "claim": "Fifth", "chunk_id": "c1", "polarity": "warning", "confidence": 7},
            ],
            "notes": "single note",
        },
        [passage],
    )
    assert [c.confidence for c in batch.claims] == [0.72, 1.0, 0.0]
    assert batch.notes == ["single note"]

    bundle = EvidenceBundle(passages=[passage], total_tokens=10, cpg_count=1, emr_count=0, lit_count=0)
    rendered, provenance = SynthesisAgent(None)._render(
        {
            "answer": "Guideline supports review.",
            "evidence_used": ["c1", "fake"],
            "contraindications_risks": "Check renal function.",
            "next_steps": None,
        },
        bundle,
    )
    assert provenance.cited_chunk_ids == ["c1"]
    assert provenance.rejected_chunk_ids == ["fake"]
    assert "- Check renal function." in rendered

    repeated, repeated_provenance = SynthesisAgent(None)._render(
        {
            "answer": "Guideline supports review.",
            "evidence_used": ["c1", "c1"],
        },
        bundle,
    )
    assert repeated_provenance.cited_chunk_ids == ["c1"]
    assert repeated.count("- c1:") == 1
