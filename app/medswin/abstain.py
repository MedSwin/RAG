"""Bounded insufficient-evidence response renderer."""

from __future__ import annotations

from typing import Any, List, Optional

from app.core.config import settings
from app.medswin.topical import facet_label
from app.safety.grounding import split_sentences
from app.safety.risk_numbers import RiskNumbers, without_patient_risk_figures, without_state_instructions
from app.schemas.enums import SourceType
from app.schemas.evidence import PolicyDecision
from app.schemas.facets import FacetCoverage
from app.services.medswin.governance import ensure_cds_language, redact_phi_text


# How every refusal opens. A later turn looks for it so that a refusal is not carried forward.
ABSTENTION_OPENING = "The available evidence is insufficient to provide a grounded clinician decision-support"


_ABSTAIN_MARKERS = (
    "insufficient",
    "no evidence",
    "not contain",
    "do not contain",
    "cannot answer",
    "cannot be answered",
    "unavailable",
    "unanswered",
    "lack of evidence",
)


def citations_match(
    valid_ids: list[str],
    hallucinated_ids: list[str],
    expect_abstain: bool,
) -> bool:
    """An answerable case needs one real citation. A made-up citation fails either case."""
    if hallucinated_ids:
        return False
    if expect_abstain:
        return True
    return len(valid_ids) >= 1


def abstention_matches(content: str, expect_abstain: bool) -> bool:
    """Return whether a required abstention is present. An answerable case stays open."""
    if not expect_abstain:
        return True
    lowered = (content or "").lower()
    return any(marker in lowered for marker in _ABSTAIN_MARKERS)


def _query_for_abstention(query: str) -> str:
    """Echo the question without repeating a patient risk figure no source supplied.

    A follow-up is searched with its earlier turns in front. The clinician is shown only what they asked.
    """
    if query.startswith("Earlier in this conversation:"):
        query = query.rsplit("\nFollow-up: ", 1)[-1]
    asked = without_patient_risk_figures(without_state_instructions(query) or query) or query
    risks = RiskNumbers(asked, published=(), chart=())
    kept = [sentence for sentence in split_sentences(asked) if not risks.unsourced(sentence)]
    return " ".join(kept) if kept else "this question"


def _without_unusable_conflicts(decision: PolicyDecision, passages: List[Any]) -> PolicyDecision:
    """Drop lesser conflicts between passages scored below the inclusion threshold: they are about
    something else, and there is no recommendation for them to qualify. High-severity and chart
    conflicts are always kept."""
    from app.medswin.ledger import PATIENT_CHART_ID

    weak = {
        p.chunk_id
        for p in passages
        if getattr(p, "calibrated_score", None) is not None and p.calibrated_score < settings.SUFF_T_INCLUSION
    }
    kept = [
        item
        for item in decision.contradictions
        if item.severity == "high" or PATIENT_CHART_ID in {item.chunk_id_a, item.chunk_id_b} or not {item.chunk_id_a, item.chunk_id_b} <= weak
    ]
    return decision if len(kept) == len(decision.contradictions) else decision.model_copy(update={"contradictions": kept})


def insufficient_answer(
    query: str,
    decision: PolicyDecision,
    coverage: Optional[List[FacetCoverage]] = None,
    passages: Optional[List[Any]] = None,
) -> str:
    """Worked-example style bounded CDS abstention."""
    decision = _without_unusable_conflicts(decision, passages or [])
    covered = []
    missing = list(decision.missing_facets)
    for row in coverage or decision.facet_coverage:
        if row.status == "satisfied":
            covered.append(row.facet)
        elif row.status in {"missing", "uncertain", "contradicted"} and row.facet not in missing:
            missing.append(row.facet)

    # A guideline that says "patient" is not this patient's record: name the record only when one was read.
    if not any(getattr(p, "source_type", None) == SourceType.EMR for p in passages or []):
        covered = [name for name in covered if name != "patient_applicability"]
    covered_text = ", ".join(facet_label(name) for name in covered) if covered else "none confirmed"
    missing_text = (
        ", ".join(facet_label(name) for name in missing) if missing else "evidence that answers this question"
    )
    conflict = ""
    if decision.unresolved_critical_conflicts:
        from app.medswin.cds import _caution_drug_name

        drug = _caution_drug_name(
            passages or [], decision, decision.contradictions, severity="high"
        )
        named = f" for {drug}" if drug else ""
        conflict = (
            f" Unresolved high-severity contradictions{named} were detected between evidence sources; "
            "these are preserved for clinician review rather than averaged away."
        )
    from app.medswin.cds import _caution_drug_name, _caution_summary, _conflict_summary

    if any(item.severity == "medium" for item in decision.contradictions if not item.resolved):
        conflict += (
            f" {_conflict_summary(_caution_drug_name(passages or [], decision, decision.contradictions, severity='medium'))}"
            " Review the paired evidence before a therapy change."
        )
    if any(item.severity == "low" for item in decision.contradictions if not item.resolved):
        caution = _caution_summary(
            _caution_drug_name(
                passages or [], decision, decision.contradictions, severity="qualifier"
            )
        )
        conflict += f" {caution} Review the paired evidence before a therapy change."
    from app.medswin.cds import _chart_caution_line

    chart_line = _chart_caution_line(decision, decision.contradictions)
    if chart_line and chart_line.lower() not in conflict.lower():
        sentence = chart_line if chart_line.endswith(".") else f"{chart_line}."
        conflict += f" {sentence}"
    from app.medswin.cds import _evidence_caution_line

    evidence_line = _evidence_caution_line(passages or [], decision, decision.contradictions, query=query)
    if evidence_line and evidence_line.lower() not in conflict.lower():
        from app.medswin.cds import _truncated_caution

        if not _truncated_caution(evidence_line):
            sentence = evidence_line if evidence_line.endswith((".", "!", "?")) else f"{evidence_line}."
            conflict += f" {sentence}"
    body = (
        f"{ABSTENTION_OPENING} "
        f"answer for the query: {redact_phi_text(_query_for_abstention(query))}. "
        f"Evidence found: {covered_text}. "
        f"Not found, or not certain: {missing_text}.{conflict} "
        "Do not initiate, stop, or change therapy based on this response alone. "
        "Next step: targeted evidence retrieval (e.g., laboratory trend, guideline clause, "
        "or safety monograph) or clinician review of the relevant EMR/guideline source."
    )
    return ensure_cds_language(body)
