"""The reviewable basis shown with each answer.

FDA's clinical decision support criterion on independent review, and the transparency duties in
the EU AI Act and the Australian Privacy Act, all ask that a clinician can see what an answer rests
on. This builds that view from data the pipeline already holds: no model call, no new claim.
"""

from __future__ import annotations

from typing import Any, Dict, List

from app.medswin.topical import LITERATURE_CAVEAT, key_terms

INTENDED_USE = (
    "Clinician decision support. It summarises retrieved evidence for a clinician to review. "
    "It is not a diagnosis, an order or a replacement for clinical judgement."
)

_DEGRADED_TEXT = {
    "calibration": "Retrieval scores are uncalibrated.",
    "retrieval": "Part of the evidence search failed, so some evidence may not have been read.",
    "rerank": "The reranker did not run, so the evidence was not scored for relevance.",
    "empty_corpus": "No evidence has been loaded for this organisation.",
    "empty_index": "The search index is empty or missing, so stored passages could not be searched.",
    "no_embeddings": "Stored passages have no embeddings, so they could not be searched.",
    "empty_retrieval": "The search returned no passages.",
    "session": "The conversation could not be saved.",
    "synthesis": "The model's structured answer was unusable.",
    "grounding": "Sentences were removed because they were not supported by the shown evidence.",
    "unverified": "The claim verifier could not run, so sentences were not checked against the evidence.",
    "error": "Part of the pipeline failed; the answer may be incomplete.",
    "local_model_low_reliability": "Produced by the local model, which is less reliable on this task.",
    "medication_rules": "The patient chart could not be read, so the drug-allergy and interaction rules ran without it.",
    "patient_context": "The patient chart could not be read, so the answer is general, not specific to this patient.",
    "premise": "The check of the question's claim against the evidence failed, so the answer was written without it.",
    "decision": "The yes/no decision model was unavailable, so the local model decided alone.",
    "generation": "The model's reply was cut off or was not held to the answer format.",
    "deadline": "The request ran out of time before the evidence check finished.",
}


def _why_cited(query: str, text: str) -> List[str]:
    low = (text or "").lower()
    hits: List[str] = []
    for term in key_terms(query):
        stem = term[: max(5, len(term) - 2)] if len(term) > 6 else term
        if stem in low and term not in hits:
            hits.append(term)
        if len(hits) == 4:
            break
    return hits


def _chart_found(response: Any, passages: list) -> bool:
    """Whether any chart text reached the answer: a chart passage in the evidence, or chart
    passages read for the medication rules (UI audit F7)."""
    for passage in passages:
        source = getattr(passage, "source_type", "")
        if str(getattr(source, "value", source)).upper() == "EMR":
            return True
    medication = getattr(response, "medication_safety", None) or {}
    return int(medication.get("chart_passages") or 0) > 0 if isinstance(medication, dict) else False


def build_basis(response: Any, query: str, patient_requested: bool = False) -> Dict[str, Any]:
    """Return the basis for a ChatResponse-like object. Pure; reads fields only."""
    artifact = getattr(response, "answer_artifact", None)
    decision = getattr(response, "policy_decision", None)
    provenance = getattr(response, "answer_provenance", None)
    bundle = getattr(response, "evidence_bundle", None)
    abstained = bool(artifact and artifact.abstained) or bool(decision and not decision.passed)
    answer_text = str(getattr(response, "answer", "") or "")
    caveat = LITERATURE_CAVEAT in answer_text

    state = "withheld" if abstained else "answered_with_caveat" if caveat else "answered"
    cited = set(getattr(provenance, "cited_chunk_ids", None) or [])
    passages = list(getattr(bundle, "passages", None) or [])
    shown = [p for p in passages if p.chunk_id in cited] if cited else passages[:5]

    evidence: List[Dict[str, Any]] = []
    for p in shown:
        meta = getattr(p, "metadata", None) or {}
        evidence.append(
            {
                "chunk_id": p.chunk_id,
                "doc_id": p.doc_id,
                "source_type": getattr(p.source_type, "value", str(p.source_type)),
                "why_cited": _why_cited(query, p.text),
                "score": round(float(p.calibrated_score), 3) if p.calibrated_score is not None else None,
                "published": meta.get("published") or meta.get("year") or meta.get("date"),
                "snippet": (p.text or "")[:240],
            }
        )

    degraded = [name for name, on in (getattr(response, "degraded_mode", None) or {}).items() if on]
    limitations = [_DEGRADED_TEXT.get(name, f"Degraded: {name}.") for name in degraded]
    source_types = {e["source_type"] for e in evidence}
    if evidence and not source_types & {"CPG", "SAFETY"}:
        limitations.append("No guideline or drug-safety source supports this answer.")

    removed = len(getattr(provenance, "unsupported_claims", None) or [])
    return {
        "intended_use": INTENDED_USE,
        "decision": state,
        "reason": (decision.reason if decision and abstained else None),
        "inputs": {
            "query_characters": len(query or ""),
            "patient_requested": bool(patient_requested),
            # True only when chart text was found; a mistyped patient ID gives a general answer.
            "patient_chart_used": bool(patient_requested) and _chart_found(response, passages),
            "evidence_candidates": len(passages),
        },
        "evidence": evidence,
        "claim_support": {
            "statements_linked": len(getattr(provenance, "statements", None) or []),
            "sentences_removed_as_unsupported": removed,
        },
        "limitations": limitations,
    }
