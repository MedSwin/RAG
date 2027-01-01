"""Stage-1 hybrid retrieval + Stage-2 rerank orchestration helpers."""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple, Sequence, Union

import numpy as np

from app.core.config import settings
from app.retrieval.dense import DenseRetriever
from app.retrieval.hints import apply_hints
from app.retrieval.lexical import LexicalRetriever
from app.safety.patient_text import reranker_text
from app.schemas.enums import SourceType
from app.schemas.evidence import CandidatePassage, EvidenceBundle
from app.schemas.facets import ClinicalFacet, FacetCoverage
from app.schemas.evidence import ContradictionPair, EvidenceLedgerEntry, PolicyDecision
from app.schemas.traces import RerankTrace, RetrievalTrace
from app.scoring.calibrate import apply_calibration, clamp, get_calibration_store
from app.scoring.coverage import score_passage_facets
from app.scoring.fusion import compute_fusion_scores
from app.scoring.utility import select_bundle, token_count
from app.services.adapters.reranker import RerankerClient

logger = logging.getLogger(__name__)

SOURCE_BALANCE_PROBES = (SourceType.CPG, SourceType.LIT, SourceType.EMR, SourceType.SAFETY)


def _stage_error(stage: Any) -> Optional[str]:
    error = getattr(stage, "last_error", None)
    return str(error) if error else None


_LEXICAL_CAUTION_RESERVE = 12


def _with_lexical_cautions(
    ordered: List[CandidatePassage],
    limit: int,
) -> List[CandidatePassage]:
    """Keep a lexical caution when dense hits fill the rerank pool."""
    from app.agents.base import _is_prompt_caution, _make_room_for_new_drug

    pool = list(ordered[:limit])
    kept = {item.chunk_id for item in pool}
    lexical: List[CandidatePassage] = []
    dense: List[CandidatePassage] = []
    for candidate in ordered[limit:]:
        if candidate.chunk_id in kept or not _is_prompt_caution(candidate):
            continue
        if candidate.lexical_score is not None:
            lexical.append(candidate)
        else:
            dense.append(candidate)
    extra: List[CandidatePassage] = []
    for candidate in lexical + dense:
        if len(extra) >= _LEXICAL_CAUTION_RESERVE:
            extra = [
                item[0]
                for item in _make_room_for_new_drug(
                    [(item,) for item in extra],
                    lambda item: item[0].text or "",
                    candidate.text or "",
                    True,
                )
            ]
        if len(extra) >= _LEXICAL_CAUTION_RESERVE:
            continue
        extra.append(candidate)
        kept.add(candidate.chunk_id)
    return pool + extra


def _trace_candidates(pool: List[CandidatePassage], limit: int = 40) -> List[Dict[str, Any]]:
    """List the top rows and any later caution the pool still holds."""
    from app.agents.base import _is_prompt_caution

    shown = list(pool[:limit])
    shown_ids = {item.chunk_id for item in shown}
    for candidate in pool[limit:]:
        if candidate.chunk_id in shown_ids or not _is_prompt_caution(candidate):
            continue
        shown.append(candidate)
        shown_ids.add(candidate.chunk_id)
    return [
        {
            "chunk_id": item.chunk_id,
            "source_type": item.source_type.value,
            "dense_score": item.dense_score,
            "lexical_score": item.lexical_score,
            "retrieved_by": item.retrieved_by,
        }
        for item in shown
    ]


def _trace_scores(candidates: List[CandidatePassage], limit: int = 40) -> List[Dict[str, Any]]:
    """List the top rerank scores and any later caution."""
    from app.agents.base import _is_prompt_caution

    shown = list(candidates[:limit])
    shown_ids = {item.chunk_id for item in shown}
    for candidate in candidates[limit:]:
        if candidate.chunk_id in shown_ids or not _is_prompt_caution(candidate):
            continue
        shown.append(candidate)
        shown_ids.add(candidate.chunk_id)
    return [
        {
            "chunk_id": item.chunk_id,
            "p_hat": item.calibrated_score,
            "logit": (item.metadata or {}).get("rerank_logit"),
        }
        for item in shown
    ]


class HybridRetriever:
    """Two-stage hybrid retriever with calibrated reranking."""

    def __init__(self, reranker_client: Optional[RerankerClient] = None):
        self.dense = DenseRetriever()
        self.lexical = LexicalRetriever()
        self.reranker_client = reranker_client
        self.calibration = get_calibration_store()

    def _union(
        self,
        dense_candidates: List[CandidatePassage],
        lexical_candidates: List[CandidatePassage],
    ) -> List[CandidatePassage]:
        merged: Dict[str, CandidatePassage] = {}
        for candidate in dense_candidates:
            merged[candidate.chunk_id] = candidate
        for candidate in lexical_candidates:
            if candidate.chunk_id in merged:
                merged[candidate.chunk_id].lexical_score = candidate.lexical_score
                tags = set(merged[candidate.chunk_id].retrieved_by) | set(candidate.retrieved_by)
                merged[candidate.chunk_id].retrieved_by = sorted(tags)
            else:
                merged[candidate.chunk_id] = candidate
        return list(merged.values())

    def _normalize(self, candidates: List[CandidatePassage]) -> None:
        lexical_scores = [c.lexical_score for c in candidates if c.lexical_score is not None]
        # Dense scores are already cosine similarities. Min-max would turn 0.91 and 0.90 into 1 and 0.
        if lexical_scores and max(lexical_scores) > min(lexical_scores):
            lo, hi = min(lexical_scores), max(lexical_scores)
            for c in candidates:
                if c.lexical_score is not None:
                    c.lexical_score = (c.lexical_score - lo) / (hi - lo)

    async def retrieve(
        self,
        query: str,
        query_embedding: np.ndarray,
        org_id: str,
        top_k: Optional[int] = None,
        source_type_filter: Optional[SourceType] = None,
        patient_id: Optional[str] = None,
        hints: Optional[Dict[str, Any]] = None,
        constraints: Optional[Dict[str, Any]] = None,
    ) -> Tuple[List[CandidatePassage], RetrievalTrace]:
        expanded, constraints, k, hint_source = apply_hints(query, constraints, hints, top_k)
        effective_source = source_type_filter or hint_source

        dense = await self.dense.retrieve(
            query_embedding, org_id, k, effective_source, patient_id, constraints
        )
        stage_error = _stage_error(self.dense)
        if stage_error:
            return [], RetrievalTrace(error=stage_error, hints=hints or {})
        lexical = []
        if settings.ENABLE_BM25:
            lexical = await self.lexical.retrieve(
                expanded, org_id, k, effective_source, patient_id, constraints
            )
            stage_error = _stage_error(self.lexical)
            if stage_error:
                return [], RetrievalTrace(error=stage_error, hints=hints or {})
        all_candidates = self._union(dense, lexical)

        # Source-balanced probes for mixed-source CDS
        if effective_source is None and str((constraints or {}).get("source_policy") or "ANY").upper() == "ANY":
            for source_type in SOURCE_BALANCE_PROBES:
                source_constraints = dict(constraints or {})
                source_constraints["source_policy"] = f"{source_type.value}_ONLY"
                d = await self.dense.retrieve(
                    query_embedding, org_id, max(1, k // 2), source_type, patient_id, source_constraints
                )
                stage_error = _stage_error(self.dense)
                if stage_error:
                    return [], RetrievalTrace(error=stage_error, hints=hints or {})
                l = []
                if settings.ENABLE_BM25:
                    l = await self.lexical.retrieve(
                        expanded, org_id, max(1, k // 2), source_type, patient_id, source_constraints
                    )
                    stage_error = _stage_error(self.lexical)
                    if stage_error:
                        return [], RetrievalTrace(error=stage_error, hints=hints or {})
                all_candidates = self._union(all_candidates, self._union(d, l))

        self._normalize(all_candidates)
        all_candidates.sort(key=lambda c: (c.dense_score or 0.0, c.lexical_score or 0.0), reverse=True)
        # TopK' for reranking pool. A lexical caution can still enter after the cut.
        pool = _with_lexical_cautions(all_candidates, max(k, settings.CANDIDATE_K))
        trace = RetrievalTrace(
            dense_count=len(dense),
            lexical_count=len(lexical),
            union_count=len(pool),
            hints=hints or {},
            candidates=_trace_candidates(pool),
        )
        return pool, trace

    async def rerank(
        self,
        query: str,
        candidates: List[CandidatePassage],
        also: Union[str, Sequence[str], None] = None,
    ) -> Tuple[List[CandidatePassage], RerankTrace]:
        """Score each passage against ``query`` and each wording in ``also``, keeping its highest score."""
        if not self.reranker_client or not candidates:
            return candidates, RerankTrace(calibration_version=self.calibration.version)
        try:
            passages = [reranker_text(c) for c in candidates]
            raw = await self.reranker_client.rerank(query, passages, return_logits=True)
            calibrated = apply_calibration(raw, self.calibration)
            for wording in [also] if isinstance(also, str) else (also or []):
                calibrated = await self._keep_higher(calibrated, wording, passages)
            for result in calibrated:
                idx = result["index"]
                if idx < len(candidates):
                    p_hat = clamp(result.get("p_hat", 0.0))
                    candidates[idx].rerank_score = p_hat
                    candidates[idx].calibrated_score = p_hat
                    candidates[idx].metadata["rerank_logit"] = result.get("logit")
                    candidates[idx].metadata["calibration_version"] = result.get("calibration_version")
            candidates.sort(key=lambda x: x.rerank_score or 0.0, reverse=True)
            version = calibrated[0].get("calibration_version") if calibrated else self.calibration.version
            trace = RerankTrace(
                calibration_version=version,
                scores=_trace_scores(candidates),
            )
            return candidates, trace
        except Exception as exc:  # noqa: BLE001
            logger.warning("Reranking failed: %s", exc)
            return candidates, RerankTrace(calibration_version="identity:rerank-error", error=str(exc))

    async def _keep_higher(self, calibrated: list, also: str, passages: List[str]) -> list:
        """The higher of each passage's two scores. A failed second pass leaves the first as it was."""
        try:
            raw = await self.reranker_client.rerank(also, passages, return_logits=True)
            second = apply_calibration(raw, self.calibration)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Second ranking pass failed; keeping the first: %s", exc)
            return calibrated
        best = {result["index"]: result for result in calibrated}
        for result in second:
            held = best.get(result["index"])
            if held is None or result.get("p_hat", 0.0) > held.get("p_hat", 0.0):
                best[result["index"]] = result
        return list(best.values())

    def compute_fusion_scores(self, candidates: List[CandidatePassage]) -> List[CandidatePassage]:
        """Legacy-compatible fusion entrypoint."""
        return compute_fusion_scores(candidates)

    def select_with_mmr(
        self,
        candidates: List[CandidatePassage],
        query_embedding=None,
        max_chunks: Optional[int] = None,
        token_budget: Optional[int] = None,
        facets: Optional[List[ClinicalFacet]] = None,
    ) -> List[CandidatePassage]:
        """Legacy-compatible budgeted selection entrypoint."""
        return select_bundle(
            candidates,
            facets=facets,
            max_chunks=max_chunks,
            token_budget=token_budget,
        )

    def fuse_and_select(
        self,
        candidates: List[CandidatePassage],
        facets: Optional[List[ClinicalFacet]] = None,
        agent_weights: Optional[Dict[str, float]] = None,
    ) -> List[CandidatePassage]:
        """Compatibility wrapper for callers that only need packed evidence."""
        ranked = self.rank(candidates, facets=facets)
        return self.select(ranked, facets=facets, agent_weights=agent_weights)

    def rank(
        self,
        candidates: List[CandidatePassage],
        facets: Optional[List[ClinicalFacet]] = None,
    ) -> List[CandidatePassage]:
        """Score and order candidates before MMR/token packing.

        This is intentionally separate from :meth:`select`: application
        generation still receives the compact evidence bundle while v2 callers
        can audit the final document ranking without increasing context size.
        """
        for candidate in candidates:
            if facets:
                score_passage_facets(candidate, facets)
        fused = compute_fusion_scores(candidates)
        return sorted(
            fused,
            key=lambda candidate: (
                -(candidate.fusion_score if candidate.fusion_score is not None else -1.0),
                str(candidate.doc_id or candidate.chunk_id),
                candidate.chunk_id,
            ),
        )

    def select(
        self,
        ranked_candidates: List[CandidatePassage],
        facets: Optional[List[ClinicalFacet]] = None,
        agent_weights: Optional[Dict[str, float]] = None,
        token_budget: Optional[int] = None,
    ) -> List[CandidatePassage]:
        """Apply MMR/token selection to an already-ranked candidate pool."""
        return select_bundle(
            ranked_candidates,
            facets=facets,
            agent_weights=agent_weights,
            token_budget=token_budget,
        )

    def build_bundle(
        self,
        passages: List[CandidatePassage],
        facet_coverage: Optional[List[FacetCoverage]] = None,
        evidence_ledger: Optional[List[EvidenceLedgerEntry]] = None,
        contradictions: Optional[List[ContradictionPair]] = None,
        policy_decision: Optional[PolicyDecision] = None,
    ) -> EvidenceBundle:
        total_tokens = sum(token_count(p) for p in passages)
        cpg_count = sum(1 for p in passages if p.source_type == SourceType.CPG)
        emr_count = sum(1 for p in passages if p.source_type == SourceType.EMR)
        lit_count = sum(1 for p in passages if p.source_type == SourceType.LIT)
        safety_count = sum(1 for p in passages if p.source_type == SourceType.SAFETY)
        n = len(passages) or 1
        return EvidenceBundle(
            passages=passages,
            total_tokens=total_tokens,
            cpg_count=cpg_count,
            emr_count=emr_count,
            lit_count=lit_count,
            safety_count=safety_count,
            coverage_ratios={
                "cpg_ratio": cpg_count / n if passages else 0.0,
                "emr_ratio": emr_count / n if passages else 0.0,
                "lit_ratio": lit_count / n if passages else 0.0,
                "safety_ratio": safety_count / n if passages else 0.0,
            },
            facet_coverage=facet_coverage or [],
            evidence_ledger=evidence_ledger or [],
            contradictions=contradictions or [],
            policy_decision=policy_decision,
        )


# Backward-compatible alias used by older imports
RetrievalPipeline = HybridRetriever
