"""Evidence-sufficiency gate (Answer / Retrieve-More / Insufficient)."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Dict, List, Optional

from app.core.config import settings
from app.schemas.enums import ClinicalScope, PolicyAction, SourceType
from app.schemas.evidence import (
    CandidatePassage,
    ContradictionPair,
    PolicyDecision,
    QuerySpec,
    SufficiencyDecision,
)
from app.schemas.facets import ClinicalFacet, FacetCoverage
from app.schemas.traces import SufficiencyCheck
from app.medswin.topical import (
    TOPICAL_FACET,
    asks_for_chart_fact,
    clinical_evidence_is_relevant,
    facet_label,
    names_missing_from,
    question_in_scope,
    topical_coverage,
)
from app.scoring.coverage import compute_facet_coverage
from app.scoring.utility import estimate_marginal_utility_per_token
from app.medswin.ledger import detect_contradictions


def _passage_confidence(passage: CandidatePassage) -> Optional[float]:
    """Use the calibrated score only. A fusion or dense fallback must not clear 0.55."""
    if passage.calibrated_score is None:
        return None
    return float(passage.calibrated_score)


STRONG, MODERATE, LIMITED, WITHHELD = "strong", "moderate", "limited", "withheld"

_NOT_ENOUGH = "Evidence remains insufficient for clinician CDS after policy-bounded retrieval."
_SOURCE_FACETS = {
    "guideline_concordance": (SourceType.CPG, "guideline"),
    "safety_contraindications": (SourceType.SAFETY, "drug-safety source"),
    "patient_applicability": (SourceType.EMR, "patient record"),
}


def has_identity(passage: CandidatePassage) -> bool:
    """Whether a passage can be cited: it names its chunk, its document and its kind of source."""
    return bool(passage.chunk_id) and bool(passage.doc_id) and bool(passage.source_type)


def _can_supply_name(passage: CandidatePassage) -> bool:
    """A named passage may support a limited answer at 0.50. A 0.10 mention may not."""
    if (passage.metadata or {}).get("weak_provenance"):
        return False
    score = _passage_confidence(passage)
    if score is None:
        return passage.fusion_score is not None or passage.dense_score is not None
    return score >= 0.50


def _usable(passages: List[CandidatePassage]) -> tuple[List[CandidatePassage], float]:
    """Return the passages that clear inclusion, and their mean score.

    A weak passage is left out. It does not veto a strong one (ADR 0008). When none clears
    inclusion the mean is over every scored passage, so the audit still shows how weak they were.
    """
    known = [(p, score) for p in passages if (score := _passage_confidence(p)) is not None]
    strong = [(p, score) for p, score in known if score >= settings.SUFF_T_INCLUSION]
    scores = [score for _, score in strong or known]
    return [p for p, _ in strong], sum(scores) / len(scores) if scores else 0.0


def _missing_source_gaps(missing: List[str], needs_source: bool, sources: set) -> List[str]:
    """Say in plain words which kinds of evidence were not found."""
    gaps = []
    covered = set()
    if needs_source and not sources & {SourceType.CPG, SourceType.SAFETY}:
        gaps.append("No guideline or drug-safety source was found for this question.")
        covered = {"guideline_concordance", "safety_contraindications"}
    for name in missing:
        if name in covered:
            continue
        source, label = _SOURCE_FACETS.get(name, (None, ""))
        if source is not None and source not in sources:
            gaps.append(f"No {label} was found for this question.")
        else:
            gaps.append(f"The evidence found only partly covers {facet_label(name)}.")
    return gaps


class EvidenceGate:
    """Grade the evidence: strong, moderate, limited or withheld (ADR 0008)."""

    def __init__(self):
        self.max_loops = settings.MAX_RETRIEVE_LOOPS
        self.last_decision: Optional[PolicyDecision] = None
        self.last_coverage: List[FacetCoverage] = []
        self.last_contradictions: List[ContradictionPair] = []

    def _clinical_scope(self, constraints: Dict[str, Any]) -> ClinicalScope:
        try:
            return ClinicalScope(constraints.get("clinical_scope") or settings.DEFAULT_CLINICAL_SCOPE)
        except ValueError:
            return ClinicalScope.CLINICIAN_CDS

    def _retrieval_hints(
        self,
        missing: List[str],
        contradictions: List[ContradictionPair],
    ) -> Dict[str, Any]:
        hints: Dict[str, Any] = {
            "increase_k": True,
            "relax_filters": False,
            "expand_synonyms": bool(missing),
            "missing_facets": missing,
            "exclusive_source": False,
        }
        routed: List[str] = []
        sources: List[str] = []
        if "guideline_concordance" in missing:
            routed.append("guideline")
            sources.append(SourceType.CPG.value)
        if "evidence_quality" in missing:
            routed.append("quality")
            sources.append(SourceType.CPG.value)
        if "patient_applicability" in missing:
            routed.append("emr")
            sources.append(SourceType.EMR.value)
        if "safety_contraindications" in missing:
            hints["safety_search"] = True
            hints["relax_filters"] = True
            routed.append("safety")
            sources.append(SourceType.SAFETY.value)
        if any(not item.resolved for item in contradictions):
            hints["contradiction_review"] = True
            hints["relax_filters"] = True
            routed.append("critic")
        unique_sources = list(dict.fromkeys(sources))
        if len(unique_sources) == 1:
            hints["focus_source"] = unique_sources[0]
            hints["exclusive_source"] = True
        elif unique_sources:
            hints["focus_source"] = unique_sources[0]
            hints["exclusive_source"] = False
        hints["routed_agent"] = routed[0] if routed else None
        hints["routed_agents"] = routed
        return hints

    def decide(
        self,
        ledger,
        facets: List[ClinicalFacet],
        passages: List[CandidatePassage],
        iteration: int,
        clinical_scope: ClinicalScope,
        contradictions: Optional[List[ContradictionPair]] = None,
        stop_retrieval: bool = False,
        query: Optional[str] = None,
    ) -> PolicyDecision:
        """Withhold for a blocker, otherwise answer with a grade and the gaps stated.

        ``query`` lets a clinical question with a missing source type be answered as limited: the
        evidence must first be shown to be about what the question names. Without it the gate cannot
        tell incomplete evidence from irrelevant evidence, so a missing facet still withholds.
        """
        # Read before weak passages are left out: a weak passage may not support an answer, but a
        # warning in it still counts.
        contradictions = contradictions if contradictions is not None else detect_contradictions(ledger)
        usable, mean_confidence = _usable(passages)
        below_inclusion = False
        # ADR 0008: withhold only when there is no relevant evidence. A named, on-topic
        # passage below 0.55, or a rerank miss, is answered as limited rather than hidden.
        # A stronger unnamed hit must not hide that named passage. A 0.10 mention still cannot
        # supply the name.
        if query and passages and names_missing_from(query, usable):
            named = [
                p
                for p in passages
                if _can_supply_name(p) and not names_missing_from(query, [p])
            ]
            if named and not names_missing_from(query, usable + named):
                usable = list({p.chunk_id: p for p in [*usable, *named]}.values())
                below_inclusion = True
                scores = [
                    score
                    for p in usable
                    if (score := (_passage_confidence(p) or p.fusion_score or p.dense_score)) is not None
                ]
                mean_confidence = sum(scores) / len(scores) if scores else 0.0
        # ADR 0008 (approved by the owner, 2026-12-31): a usable passage flagged weak_provenance is
        # dropped from the usable set. So is one without a source identity (owner, 2027-01-01). The
        # answer is withheld for identity only when nothing that could support it has one.
        usable_before_drop = usable
        if any((p.metadata or {}).get("weak_provenance") or not has_identity(p) for p in usable):
            usable = [p for p in usable if not (p.metadata or {}).get("weak_provenance") and has_identity(p)]
            scores = [
                score
                for p in usable
                if (score := (_passage_confidence(p) or p.fusion_score or p.dense_score)) is not None
            ]
            mean_confidence = sum(scores) / len(scores) if scores else 0.0
        weak_ids = {p.chunk_id for p in passages} - {p.chunk_id for p in usable} if usable else set()
        ledger = [entry for entry in ledger if entry.chunk_id not in weak_ids]
        ledger_facets = [f for f in facets if f.name != TOPICAL_FACET]
        coverage = compute_facet_coverage(ledger_facets, ledger) if ledger_facets else []
        coverage += [
            topical_coverage(f, usable or passages, settings.SUFF_T_INCLUSION)
            for f in facets
            if f.name == TOPICAL_FACET
        ]
        missing = [
            item.facet
            for item in coverage
            if item.required
            and (
                item.lower_confidence_bound < item.threshold
                or item.entropy > settings.SUFF_MAX_ENTROPY
            )
        ]
        unresolved = [item for item in contradictions if not item.resolved]
        unresolved_critical = any(item.severity == "high" for item in unresolved)
        marginal = estimate_marginal_utility_per_token(passages, coverage)
        can_retrieve_more = iteration < self.max_loops - 1 and not stop_retrieval
        inclusion_ok = bool(usable)
        mean_ok = inclusion_ok and mean_confidence >= settings.SUFF_T_MEAN_CONF
        sourced = usable_before_drop or passages
        provenance_ok = not sourced or any(has_identity(p) for p in sourced)
        from app.medswin.cds import _caution_drug_name, _caution_summary, _conflict_summary

        medium_open = any(not item.resolved and item.severity == "medium" for item in unresolved)
        low_open = any(not item.resolved and item.severity == "low" for item in unresolved)
        reason_parts = []
        if medium_open:
            reason_parts.append(
                _conflict_summary(
                    _caution_drug_name(passages, None, contradictions or [], severity="medium")
                )
            )
        if low_open:
            reason_parts.append(
                _caution_summary(
                    _caution_drug_name(passages, None, contradictions or [], severity="qualifier")
                )
            )
        high_name = (
            _caution_drug_name(passages, None, contradictions or [], severity="high")
            if unresolved_critical
            else ""
        )
        high_reason = (
            f"Unresolved evidence conflicts for {high_name} need clinician review."
            if high_name
            else "Unresolved evidence conflicts need clinician review."
        )
        # The only reasons to withhold (ADR 0008), most serious first.
        blocker = None
        # A high-severity caution in this patient's own chart is an unresolved high conflict, so it is
        # caught here too. A medium chart caution is stated in the gaps and the answer is graded (ADR 0008).
        if unresolved_critical:
            blocker = " ".join([high_reason, *reason_parts])
        elif query and not question_in_scope(query):
            blocker = _NOT_ENOUGH
        elif not passages:
            blocker = _NOT_ENOUGH
        elif not provenance_ok:
            blocker = "A selected passage is missing a source identity."
        elif not usable:
            blocker = f"No passage reaches the inclusion threshold {settings.SUFF_T_INCLUSION:.2f}."
        elif TOPICAL_FACET in missing or (
            missing
            and not clinical_evidence_is_relevant(
                query or "", usable, settings.SUFF_TOPICAL_THRESHOLD, settings.SUFF_T_INCLUSION
            )
        ):
            # ADR 0008: a question whose names are already in usable passages is answered
            # with the gap stated. This covers a factual topical miss, a clinical rerank miss,
            # and a clinical question whose ordinary terms are only partly covered.
            # Patient-specific lookups and missing-name cases still withhold.
            names_present_gap_only = (
                bool(query)
                and bool(usable)
                and not names_missing_from(query, usable)
                and (
                    set(missing) <= {TOPICAL_FACET}
                    or bool(names_missing_from(query, []))
                )
                and not (
                    asks_for_chart_fact(query or "")
                    and not any(p.source_type == SourceType.EMR for p in usable)
                )
            )
            if not names_present_gap_only:
                blocker = _NOT_ENOUGH
        elif query and names_missing_from(query, usable):
            blocker = _NOT_ENOUGH

        sources = {p.source_type for p in usable}
        needs_source = any(
            f.required and f.name in {"guideline_concordance", "safety_contraindications"} for f in facets
        )
        gaps = reason_parts + _missing_source_gaps(missing, needs_source, sources)
        if inclusion_ok and not mean_ok:
            gaps.append("The passages found match this question only modestly.")
        if below_inclusion:
            gaps.append("The passages found are below the usual inclusion score, so the answer is limited.")
        topical = next((item for item in coverage if item.facet == TOPICAL_FACET), None)
        partly_on_topic = bool(topical) and topical.coverage_probability < settings.SUFF_FACET_THRESHOLD
        if partly_on_topic and not missing:
            gaps.append("The evidence found only partly matches this question.")

        if blocker:
            grade = WITHHELD
        elif missing or not mean_ok or below_inclusion or (needs_source and not sources & {SourceType.CPG, SourceType.SAFETY}):
            grade = LIMITED
        elif unresolved or partly_on_topic:
            grade = MODERATE
        else:
            grade = STRONG

        passed = False
        if can_retrieve_more and grade in (LIMITED, WITHHELD):
            action = PolicyAction.RETRIEVE_MORE
            grade = None
            if blocker and blocker != _NOT_ENOUGH:
                reason = blocker
            elif not mean_ok and not missing:
                reason = (
                    f"Mean passage confidence {mean_confidence:.2f} is below {settings.SUFF_T_MEAN_CONF:.2f}."
                )
            else:
                reason = "Required evidence is missing, so another targeted search is justified."
        elif blocker:
            action = PolicyAction.INSUFFICIENT_EVIDENCE
            reason = blocker
        else:
            action = PolicyAction.ACCEPT
            passed = True
            reason = " ".join(gaps) or "The evidence found covers every part of this question."

        hints = self._retrieval_hints(missing, contradictions)
        hints["weak_passage_ids"] = sorted(weak_ids)
        hints["mean_confidence"] = round(mean_confidence, 4)
        hints["inclusion_threshold"] = settings.SUFF_T_INCLUSION
        hints["mean_confidence_threshold"] = settings.SUFF_T_MEAN_CONF
        hints["inclusion_passed"] = inclusion_ok
        hints["mean_confidence_passed"] = mean_ok
        decision = PolicyDecision(
            passed=passed,
            action=action,
            reason=reason,
            iteration=iteration,
            clinical_scope=clinical_scope,
            facet_coverage=coverage,
            contradictions=contradictions,
            marginal_utility_per_token=marginal,
            unresolved_critical_conflicts=unresolved_critical,
            missing_facets=missing,
            retrieval_hints=hints,
            routed_agent=hints.get("routed_agent"),
            grade=grade,
            gaps=gaps,
        )
        self.last_decision = decision
        self.last_coverage = coverage
        self.last_contradictions = contradictions
        return decision

    def check(
        self,
        ledger,
        facets: List[ClinicalFacet],
        passages: List[CandidatePassage],
        iteration: int = 0,
        constraints: Optional[Dict[str, Any]] = None,
        query_spec: Optional[QuerySpec] = None,
        contradictions: Optional[List[ContradictionPair]] = None,
        stop_retrieval: bool = False,
        query: Optional[str] = None,
    ) -> SufficiencyCheck:
        constraints = constraints or {}
        scope = self._clinical_scope(constraints)
        if query_spec and query_spec.clinical_scope:
            scope = query_spec.clinical_scope
        decision = self.decide(
            ledger,
            facets,
            passages,
            iteration,
            scope,
            contradictions=contradictions,
            stop_retrieval=stop_retrieval,
            query=query,
        )
        cpg = [p for p in passages if p.source_type == SourceType.CPG]
        emr = [p for p in passages if p.source_type == SourceType.EMR]
        # SUFF_T_CPG and SUFF_T_EMR scale this audit ratio. They do not accept or reject.
        if decision.retrieval_hints is not None:
            decision.retrieval_hints["source_count_audit"] = {
                "cpg": len(cpg),
                "emr": len(emr),
                "gates_action": False,
            }
        recorded_mean = (decision.retrieval_hints or {}).get("mean_confidence")
        mean_confidence = float(recorded_mean) if recorded_mean is not None else 0.0
        return SufficiencyCheck(
            iteration=iteration,
            kappa_cpg=len(cpg) / max(settings.SUFF_T_CPG, 1),
            kappa_emr=len(emr) / max(settings.SUFF_T_EMR, 1),
            mean_confidence=mean_confidence,
            passed=decision.passed,
            action_taken=decision.action.value,
            facet_coverage=decision.facet_coverage,
            contradiction_count=len(decision.contradictions),
            missing_facets=decision.missing_facets,
            marginal_utility_per_token=decision.marginal_utility_per_token,
            policy_decision=decision,
            timestamp=datetime.utcnow(),
        )

    def to_sufficiency_decision(self, decision: PolicyDecision) -> SufficiencyDecision:
        return SufficiencyDecision(
            passed=decision.passed,
            action=decision.action,
            reason=decision.reason,
            iteration=decision.iteration,
            missing_facets=decision.missing_facets,
            unresolved_critical_conflicts=decision.unresolved_critical_conflicts,
            marginal_utility_per_token=decision.marginal_utility_per_token,
            routed_agent=decision.routed_agent,
            grade=decision.grade,
            gaps=decision.gaps,
        )

    def should_retrieve_more(self, check: SufficiencyCheck) -> bool:
        return (
            not check.passed
            and check.iteration < self.max_loops - 1
            and check.action_taken == PolicyAction.RETRIEVE_MORE.value
        )
