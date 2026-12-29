"""Compatibility shim around EvidenceGate for legacy tests."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from app.medswin.gate import EvidenceGate
from app.medswin.ledger import audit_chunk_ids, build_retrieval_ledger, detect_contradictions
from app.medswin.normalize import QueryNormalizer
from app.schemas.evidence import CandidatePassage, QuerySpec
from app.schemas.facets import ClinicalFacet
from app.schemas.traces import SufficiencyCheck


class EvidenceSufficiencyPolicy:
    """Legacy-compatible wrapper over EvidenceGate + ledger builders."""

    def __init__(self):
        self.gate = EvidenceGate()
        self.last_policy_decision = None
        self.last_evidence_ledger = []
        self.last_facet_coverage = []
        self.last_contradictions = []

    def build_facets(self, query, query_spec=None, constraints=None, patient_id=None):
        return QueryNormalizer.build_facets(query, query_spec, constraints, patient_id)

    def score_passage_facets(self, passage, facets):
        from app.scoring.coverage import score_passage_facets

        return score_passage_facets(passage, facets)

    def check_sufficiency(
        self,
        passages: List[CandidatePassage],
        iteration: int = 0,
        query_spec: Optional[QuerySpec] = None,
        constraints: Optional[Dict[str, Any]] = None,
        patient_id: Optional[str] = None,
        selected_passages: Optional[List[CandidatePassage]] = None,
        query: str = "",
    ) -> SufficiencyCheck:
        facets = self.build_facets(query, query_spec, constraints, patient_id)
        review = passages if selected_passages is None else selected_passages
        ledger = build_retrieval_ledger(review, facets)
        audit_ids = audit_chunk_ids(review, passages)
        contradictions = detect_contradictions(
            build_retrieval_ledger(
                [passage for passage in passages if passage.chunk_id in audit_ids],
                facets,
            )
        )
        check = self.gate.check(
            ledger,
            facets,
            review,
            iteration,
            constraints or {},
            query_spec,
            contradictions=contradictions,
            query=query,
        )
        self.last_policy_decision = check.policy_decision
        self.last_evidence_ledger = ledger
        self.last_facet_coverage = check.facet_coverage
        self.last_contradictions = contradictions
        return check

    def should_retrieve_more(self, check: SufficiencyCheck) -> bool:
        return self.gate.should_retrieve_more(check)

    def get_retrieval_hints(self, check: SufficiencyCheck) -> Dict[str, Any]:
        if check.policy_decision:
            return check.policy_decision.retrieval_hints
        return {"increase_k": True}
