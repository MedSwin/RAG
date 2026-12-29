"""Naive-RAG baseline: embed query → dense top-K → generate.

This is the control pipeline for MedSwin evaluation. It reuses the same
embedding client, ANN index, Mongo chunk store, org/patient filters, LLM backend,
and evidence token budget as the full system. It deliberately omits BM25,
reranking, calibration, fusion, utility selection, MAC agents, the sufficiency
gate, retrieve-more, and hint expansion. An empty retrieval does not call the
generator.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from app.agents.base import prioritize_passages
from app.core import progress
from app.core.config import settings
from app.core.database import get_database
from app.medswin.ledger import build_retrieval_ledger
from app.medswin.orchestrator import with_prior_turns
from app.safety import patient_text
from app.safety.risk_scores import attach_computed_score, chart_texts_for_scores, computed_score_context
from app.services.medswin.governance import ensure_cds_language, lead_with_caution, redact_phi_text, redact_public_chat
from app.repositories.sessions import SessionRepository
from app.repositories.traces import TraceRepository
from app.retrieval.dense import DenseRetriever
from app.retrieval.filters import retrieval_filter
from app.retrieval.hybrid import HybridRetriever
from app.schemas.enums import PipelineId, PolicyAction, SourceType
from app.schemas.evidence import (
    AnswerArtifact,
    AnswerProvenance,
    CandidatePassage,
    EvidenceBundle,
    EvidenceClaim,
    EvidenceLedgerEntry,
    PolicyDecision,
    RankedEvidenceItem,
)
from app.schemas.sessions import Session
from app.schemas.traces import AgentMessage, AuditTrace, ChatResponse, RetrievalTrace, ToolCall
from app.scoring.utility import token_count
from app.services.adapters.embedding import EmbeddingClient
from app.services.adapters.llm import LLMClient
from app.services.medswin.governance import build_citation
from app.services.prompts.benchmark import normalise_exact_answer
from app.services.prompts.structured import extract_json_object
from app.safety.risk_numbers import RiskNumbers, filter_plain_answer
from app.safety.untrusted import quote_untrusted

logger = logging.getLogger(__name__)

PIPELINE_ID = PipelineId.NAIVE
NAIVE_POLICY_REASON = (
    "Naive RAG does not apply an evidence-sufficiency gate. "
    "Generation proceeds only when dense retrieval returns passages."
)


def _cosine(query: np.ndarray, vector: Sequence[float]) -> float:
    left = np.asarray(query, dtype=np.float32).reshape(-1)
    right = np.asarray(vector, dtype=np.float32).reshape(-1)
    if left.size == 0 or right.size == 0 or left.size != right.size:
        return 0.0
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom == 0.0:
        return 0.0
    return float(np.dot(left, right) / denom)


def _chunk_to_passage(chunk: Dict[str, Any], dense_score: float, retrieved_by: str) -> CandidatePassage:
    try:
        source_type = SourceType(chunk.get("source_type", "LIT"))
    except ValueError:
        source_type = SourceType.LIT
    grade = chunk.get("evidence_grade") if isinstance(chunk.get("evidence_grade"), dict) else {}
    return CandidatePassage(
        chunk_id=chunk.get("chunk_id", ""),
        doc_id=chunk.get("doc_id", ""),
        source_type=source_type,
        text=chunk.get("text") or chunk.get("content") or "",
        section=chunk.get("section"),
        offset_start=chunk.get("offset_start"),
        offset_end=chunk.get("offset_end"),
        metadata=chunk.get("metadata") or {},
        token_count=chunk.get("token_count") or (chunk.get("metadata") or {}).get("token_count"),
        evidence_grade_score=grade.get("score"),
        dense_score=dense_score,
        selected_reason="naive_dense_topk",
        retrieved_by=[retrieved_by],
    )


def _truncate_context(
    passages: List[CandidatePassage],
    max_chars: int,
    token_budget: int,
) -> List[CandidatePassage]:
    """Pack ranked naive evidence under the same token budget as full MedSwin.

    ``NAIVE_MAX_CONTEXT_CHARS`` remains a secondary safety ceiling for ordinary
    application use, but publication comparison is governed by
    ``TOKEN_BUDGET_B`` exactly like ``pack_bundle`` in the full pipeline. As in
    the full packer, one first passage is retained even if a pathological single
    passage exceeds the nominal budget; normal MedSwin chunks are ~400 tokens.
    """
    if not passages:
        return []
    passages = prioritize_passages(list(passages))
    token_budget = max(1, int(token_budget))
    char_ceiling = max(1, int(max_chars))
    kept: List[CandidatePassage] = []
    used_tokens = 0
    used_chars = 0
    for passage in passages:
        text = passage.text or ""
        passage_tokens = token_count(passage)
        would_exceed_tokens = used_tokens + passage_tokens > token_budget
        would_exceed_chars = used_chars + len(text) > char_ceiling
        if kept and (would_exceed_tokens or would_exceed_chars):
            break
        kept.append(passage)
        used_tokens += passage_tokens
        used_chars += len(text)
    return kept or passages[:1]


def _response_abstained(response: ChatResponse, decision) -> bool:
    artifact = response.answer_artifact
    if artifact is not None and artifact.abstained:
        return True
    return bool(decision and not decision.passed)


def compare_responses(
    naive: ChatResponse,
    medswin: ChatResponse,
    *,
    naive_ms: Optional[float] = None,
    medswin_ms: Optional[float] = None,
) -> Dict[str, Any]:
    """Side-by-side retrieval/generation diff for one query."""
    naive_ids = [p.chunk_id for p in naive.evidence_bundle.passages]
    medswin_ids = [p.chunk_id for p in medswin.evidence_bundle.passages]
    naive_set, medswin_set = set(naive_ids), set(medswin_ids)
    overlap = sorted(naive_set & medswin_set)
    naive_decision = naive.policy_decision
    medswin_decision = medswin.policy_decision
    return {
        "naive_chunk_ids": naive_ids,
        "medswin_chunk_ids": medswin_ids,
        "overlap_chunk_ids": overlap,
        "naive_only_chunk_ids": sorted(naive_set - medswin_set),
        "medswin_only_chunk_ids": sorted(medswin_set - naive_set),
        "overlap_count": len(overlap),
        "jaccard": (len(overlap) / len(naive_set | medswin_set)) if (naive_set or medswin_set) else 0.0,
        "naive_passage_count": len(naive_ids),
        "medswin_passage_count": len(medswin_ids),
        "naive_always_generated": not _response_abstained(naive, naive_decision),
        "medswin_abstained": _response_abstained(medswin, medswin_decision) or medswin_decision is None,
        "medswin_policy_action": medswin_decision.action.value if medswin_decision else None,
        "naive_policy_action": naive_decision.action.value if naive_decision else None,
        "naive_backend": naive.retrieval_backend,
        "medswin_backend": medswin.retrieval_backend,
        "timing_ms": {
            "naive": naive_ms if naive_ms is not None else naive.timing_ms.get("total"),
            "medswin": medswin_ms if medswin_ms is not None else medswin.timing_ms.get("total"),
        },
    }


class NaiveRAGOrchestrator:
    """Control RAG used to isolate MedSwin design effects."""

    def __init__(
        self,
        embedding_client: Optional[EmbeddingClient] = None,
        llm_client: Optional[LLMClient] = None,
        dense_retriever: Optional[DenseRetriever] = None,
    ):
        cloud_model = settings.CLOUD_MODEL if settings.CLOUD_MODE else None
        self.embedding_client = embedding_client or EmbeddingClient(settings.active_embedding_url())
        self.llm = llm_client or LLMClient(settings.active_llm_url(settings.SUPERVISOR_URL), model=cloud_model)
        self.dense = dense_retriever or DenseRetriever()
        self.bundle_builder = HybridRetriever(reranker_client=None)
        self.session_repo = SessionRepository()
        self.trace_repo = TraceRepository()

    async def _open_session(
        self,
        session_id: Optional[str],
        user_id: str,
        org_id: str,
        degraded: Dict[str, bool],
        patient_id: Optional[str] = None,
    ) -> str:
        """Open a session. A database failure does not block the answer."""
        requested = (patient_id or "").strip() or None
        try:
            if not session_id:
                session_id = str(uuid.uuid4())
                await self.session_repo.create(
                    Session(session_id=session_id, user_id=user_id, org_id=org_id, patient_id=requested),
                    org_id,
                )
            else:
                from app.medswin.orchestrator import _resume_or_create_session

                session_id = await _resume_or_create_session(
                    self.session_repo, session_id, user_id, org_id, requested
                )
        except Exception as exc:  # noqa: BLE001
            logger.error("Session persistence failed: %s", exc)
            degraded["session"] = True
            session_id = session_id or str(uuid.uuid4())
        return session_id

    async def chat(
        self,
        query: str,
        user_id: str,
        org_id: str,
        session_id: Optional[str] = None,
        patient_id: Optional[str] = None,
        constraints: Optional[Dict[str, Any]] = None,
        top_k: Optional[int] = None,
        benchmark: Optional[Dict[str, Any]] = None,
        hook_instance: Optional[str] = None,
    ) -> ChatResponse:
        started = time.perf_counter()
        constraints = constraints or {}
        raw_k = settings.NAIVE_TOP_K if top_k is None else top_k
        if top_k is None and constraints.get("top_k") is not None:
            raw_k = constraints.get("top_k")
        k = max(1, min(int(raw_k), settings.MAX_TOP_K))

        trace_id = str(uuid.uuid4())
        session_state: Dict[str, bool] = {}
        session_id = await self._open_session(session_id, user_id, org_id, session_state, patient_id)

        trace = AuditTrace(
            trace_id=trace_id,
            session_id=session_id,
            user_id=user_id,
            org_id=org_id,
            query=query,
            patient_id=patient_id,
            pipeline=PIPELINE_ID,
            generator_profile=(
                "cloud"
                if getattr(self.llm, "backend", "") == "foundry"
                else "medswin"
                if getattr(self.llm, "backend", "") == "medswin_local"
                else getattr(self.llm, "backend", "test")
            ),
            generator_model=getattr(self.llm, "model", None) or None,
            hook_instance=(hook_instance or "").strip() or None,
        )
        trace.degraded_mode.update(session_state)
        query = redact_phi_text(query)
        budget = float(settings.CHAT_DEADLINE_S or 0)

        try:
            async with asyncio.timeout(budget if budget > 0 else None):
                await patient_text.start(getattr(self.llm, "backend", ""), patient_id, org_id)
                query = patient_text.patient_text_for_model(query)
                try:
                    prior_traces = await self.trace_repo.get_by_session_id(session_id, org_id, user_id, limit=6)
                except Exception as exc:  # noqa: BLE001 - a missing history must not block the question
                    logger.warning("Conversation history unavailable: %s", type(exc).__name__)
                    prior_traces = []
                prior = [
                    (str(item.get("query") or ""), str(item.get("final_answer") or item.get("answer") or ""))
                    for item in reversed(prior_traces or [])
                    if isinstance(item, dict)
                ]
                query = with_prior_turns(query, prior)
                progress.status("searching")
                embed_started = time.perf_counter()
                from app.safety.risk_numbers import without_state_instructions

                embeddings = await self.embedding_client.embed([without_state_instructions(query) or query])
                embed_ms = (time.perf_counter() - embed_started) * 1000.0
                query_embedding = embeddings[0] if embeddings else None
                if query_embedding is None:
                    raise RuntimeError("Embedding service returned no vector for the query")

                retrieve_started = time.perf_counter()
                ranking_depth = max(k, min(int(constraints.get("ranking_depth", 20)), settings.MAX_TOP_K))
                passages, backend, retrieval_trace = await self._retrieve(
                    query_embedding, org_id, ranking_depth, patient_id, constraints
                )
                retrieve_ms = (time.perf_counter() - retrieve_started) * 1000.0
                trace.retrieval_traces.append(retrieval_trace)
                trace.retrieval_backend = backend
                trace.tool_calls.append(
                    ToolCall(
                        tool_name="retrieval.naive_dense",
                        parameters={"top_k": ranking_depth, "generation_top_k": k, "backend": backend},
                        result={"count": len(passages)},
                    )
                )

                diagnosis = await self._diagnose_corpus(org_id, patient_id, constraints)
                if not passages and self._is_infrastructure_gap(diagnosis, backend):
                    note = self._infrastructure_answer(backend, diagnosis)
                    degraded = {"no_embeddings": True} if diagnosis.get("embedded_count") == 0 else {"empty_index": True}
                    decision = PolicyDecision(
                        passed=False,
                        action=PolicyAction.INSUFFICIENT_EVIDENCE,
                        reason=note,
                        missing_facets=["retrieved_evidence"],
                    )
                    return await self._respond(
                        trace,
                        org_id,
                        passages=[], ranked_passages=[],
                        backend=backend,
                        answer=note,
                        notes=note,
                        started=started,
                        embed_ms=embed_ms,
                        retrieve_ms=retrieve_ms,
                        generate_ms=0.0,
                        degraded=degraded,
                        decision=decision,
                        abstained=True,
                    )
                if not passages:
                    reason = "Naive RAG retrieved no passages, so it did not call the generator."
                    decision = PolicyDecision(
                        passed=False,
                        action=PolicyAction.INSUFFICIENT_EVIDENCE,
                        reason=reason,
                        missing_facets=["retrieved_evidence"],
                    )
                    from app.medswin.abstain import insufficient_answer

                    return await self._respond(
                        trace,
                        org_id,
                        passages=[],
                        ranked_passages=[],
                        backend=backend,
                        answer=str(
                            attach_computed_score(
                                {"answer": insufficient_answer(query, decision), "insufficient_evidence": True},
                                query,
                                chart_texts_for_scores(query, []),
                            ).get("answer")
                            or insufficient_answer(query, decision)
                        ),
                        notes=reason,
                        started=started,
                        embed_ms=embed_ms,
                        retrieve_ms=retrieve_ms,
                        generate_ms=0.0,
                        degraded={"empty_retrieval": True},
                        decision=decision,
                        abstained=True,
                    )

                local_2k = getattr(self.llm, "backend", "") in {"medswin_local", "local_http"}
                effective_char_ceiling = (
                    min(settings.NAIVE_MAX_CONTEXT_CHARS, 2800) if local_2k else settings.NAIVE_MAX_CONTEXT_CHARS
                )
                effective_token_budget = min(settings.TOKEN_BUDGET_B, 950) if local_2k else settings.TOKEN_BUDGET_B
                packed = _truncate_context(
                    passages[:k],
                    effective_char_ceiling,
                    effective_token_budget,
                )
                packed_tokens = sum(token_count(passage) for passage in packed)
                trace.tool_calls.append(
                    ToolCall(
                        tool_name="packing.naive",
                        parameters={
                            "token_budget": effective_token_budget,
                            "char_ceiling": effective_char_ceiling,
                        },
                        result={
                            "retrieved_passages": len(passages),
                            "packed_passages": len(packed),
                            "packed_tokens": packed_tokens,
                        },
                    )
                )
                progress.status("writing")
                generate_started = time.perf_counter()
                answer, benchmark_artifact = await self._generate(query, packed, benchmark=benchmark)
                generate_ms = (time.perf_counter() - generate_started) * 1000.0
                from app.medswin.orchestrator import medication_alert_lines, run_medication_check

                chart_texts = [p.text or "" for p in packed if p.source_type == SourceType.EMR]
                check = run_medication_check(query, f"{query}\n{answer}", chart_texts)
                lines = medication_alert_lines(check)
                if lines:
                    answer = "\n".join(lines) + "\n\n" + answer
                trace.medication_safety = check.as_dict()
                return await self._respond(
                    trace,
                    org_id,
                    passages=packed,
                    ranked_passages=passages,
                    backend=backend,
                    answer=answer,
                    notes=NAIVE_POLICY_REASON,
                    started=started,
                    embed_ms=embed_ms,
                    retrieve_ms=retrieve_ms,
                    generate_ms=generate_ms,
                    benchmark_artifact=benchmark_artifact,
                )
        except Exception as exc:  # noqa: BLE001
            timed_out = isinstance(exc, TimeoutError) and budget > 0
            if timed_out:
                logger.warning("Naive request %s passed its %.0f s budget; ending it in an abstention", trace_id, budget)
            else:
                logger.error("Naive RAG failed: %s", exc, exc_info=True)
            trace.error_type = type(exc).__name__
            failure = (
                "The evidence check did not finish within the time allowed, so no answer is given."
                if timed_out
                else "Naive RAG encountered an error processing your query."
            )
            decision = PolicyDecision(
                passed=False,
                action=PolicyAction.INSUFFICIENT_EVIDENCE,
                reason=failure if timed_out else f"Naive RAG failed: {type(exc).__name__}.",
                missing_facets=["retrieved_evidence"],
            )
            degraded = {"deadline": True, "error": True} if timed_out else {"error": True}
            # A dangerous pair the question names is still worth saying when nothing else can be.
            try:
                from app.medswin.orchestrator import medication_alert_lines, run_medication_check

                check = run_medication_check(query, query, [])
                trace.medication_safety = check.as_dict()
                failure = "\n\n".join(filter(None, ["\n".join(medication_alert_lines(check)), failure]))
            except Exception as check_exc:  # noqa: BLE001
                logger.warning("Medication rules failed after a failed request: %s", type(check_exc).__name__)
                degraded["medication_rules"] = True
            return await self._respond(
                trace,
                org_id,
                passages=[], ranked_passages=[],
                backend="error",
                answer=failure,
                notes=type(exc).__name__,
                started=started,
                embed_ms=0.0,
                retrieve_ms=0.0,
                generate_ms=0.0,
                degraded=degraded,
                decision=decision,
                abstained=True,
            )

    async def _retrieve(
        self,
        query_embedding: np.ndarray,
        org_id: str,
        k: int,
        patient_id: Optional[str],
        constraints: Dict[str, Any],
    ) -> Tuple[List[CandidatePassage], str, RetrievalTrace]:
        source_type_filter = None
        if constraints.get("guideline_only"):
            source_type_filter = SourceType.CPG
        candidates = await self.dense.retrieve(
            query_embedding,
            org_id,
            k,
            source_type_filter,
            patient_id,
            constraints,
        )
        if getattr(self.dense, "last_error", None):
            raise RuntimeError(str(self.dense.last_error))
        backend = "ann"
        skipped_dim = 0
        if not candidates and settings.NAIVE_ENABLE_MONGO_FALLBACK:
            candidates, skipped_dim = await self._mongo_cosine(
                query_embedding, org_id, k, source_type_filter, patient_id, constraints
            )
            if candidates:
                backend = "mongo_cosine"
            elif skipped_dim:
                backend = "dim_mismatch"
            else:
                backend = "empty"
        elif not candidates:
            backend = "empty"

        candidates.sort(key=lambda item: item.dense_score or 0.0, reverse=True)
        selected = candidates[:k]
        trace = RetrievalTrace(
            dense_count=len(candidates),
            lexical_count=0,
            union_count=len(selected),
            hints={"pipeline": PIPELINE_ID, "backend": backend, "top_k": k},
            candidates=[
                {
                    "chunk_id": item.chunk_id,
                    "source_type": item.source_type.value,
                    "dense_score": item.dense_score,
                    "retrieved_by": item.retrieved_by,
                }
                for item in selected
            ],
        )
        return selected, backend, trace

    async def _mongo_cosine(
        self,
        query_embedding: np.ndarray,
        org_id: str,
        k: int,
        source_type_filter: Optional[SourceType],
        patient_id: Optional[str],
        constraints: Dict[str, Any],
    ) -> Tuple[List[CandidatePassage], int]:
        """Local-dev fallback when the ANN index is missing or empty."""
        filter_dict = retrieval_filter(org_id, source_type_filter, patient_id, constraints)
        filter_dict["embedding"] = {"$exists": True, "$ne": None}
        try:
            db = get_database()
            chunks = await db.chunks.find(filter_dict).to_list(length=settings.NAIVE_MONGO_SCAN_LIMIT)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Naive Mongo cosine fallback failed: %s", exc)
            return [], 0

        scored: List[CandidatePassage] = []
        skipped_dim = 0
        query_dim = int(np.asarray(query_embedding).reshape(-1).size)
        for chunk in chunks:
            embedding = chunk.get("embedding")
            if not embedding:
                continue
            if len(embedding) != query_dim:
                skipped_dim += 1
                continue
            score = _cosine(query_embedding, embedding)
            scored.append(_chunk_to_passage(chunk, score, "mongo_cosine"))
        scored.sort(key=lambda item: item.dense_score or 0.0, reverse=True)
        return scored[:k], skipped_dim

    async def _generate(
        self, query: str, passages: List[CandidatePassage], *, benchmark: Optional[Dict[str, Any]] = None
    ) -> tuple[str, Optional[AnswerArtifact]]:
        if not passages:
            raise RuntimeError("Naive RAG cannot generate without retrieved passages")
        local_2k = getattr(self.llm, "backend", "") in {"medswin_local", "local_http"}
        per_passage_cap = 2600 if local_2k else None
        blocks = []
        for idx, passage in enumerate(passages, start=1):
            body = quote_untrusted(lead_with_caution(patient_text.passage_for_model(passage)))
            if per_passage_cap:
                body = body[:per_passage_cap]
            blocks.append(f"[{idx}] chunk_id={passage.chunk_id} doc_id={passage.doc_id}\n{body}")
        context = "\n\n".join(blocks)
        emr_texts = [p.text or "" for p in passages if p.source_type == SourceType.EMR]
        chart_texts = chart_texts_for_scores(query, emr_texts)
        score_facts = computed_score_context(" ".join(chart_texts))
        if score_facts:
            context = f"{context}\n\nScores computed from the chart:\n" + "\n".join(score_facts)
        instruction = (
            "Answer the question using the retrieved passages. "
            "If the passages are weak or incomplete, still give your best answer."
        )
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a naive retrieval-augmented assistant. "
                    "Do not apply evidence-sufficiency rules, specialist critique, or abstention. "
                    f"{instruction}"
                ),
            },
            {"role": "user", "content": f"Question:\n{query}\n\nPassages:\n{context}"},
        ]
        if benchmark:
            from app.services.prompts import benchmark as benchmark_prompt
            messages[0]["content"] += benchmark_prompt.SYSTEM_SUFFIX
            response = await self.llm.call_llm(messages, json_schema=benchmark_prompt.SCHEMA)
            data = extract_json_object(str(response.get("content") or ""))
            answer = str(data.get("answer") or "").strip() or "No answer was generated."
            return answer, AnswerArtifact(
                content=answer,
                rendered_text=answer,
                exact_answer=normalise_exact_answer(data.get("exact_answer"), query),
                ideal_answer=" ".join(str(data.get("ideal_answer") or answer).split()[:200]),
                cited_chunk_ids=[passage.chunk_id for passage in self._named_in_answer(answer, passages)],
            )
        response = await self.llm.call_llm(messages)
        answer = str(response.get("content") or "").strip()
        # Naive RAG skips the evidence checks by design, but not this one: a made-up patient risk is
        # unsafe on any page (ADR 0008).
        risks = RiskNumbers(
            query,
            [p.text or "" for p in passages if p.source_type != SourceType.EMR],
            emr_texts,
        )
        filtered = filter_plain_answer(answer, risks) or "No answer was generated."
        attached = attach_computed_score({"answer": filtered}, query, chart_texts)
        return str(attached.get("answer") or filtered), None

    async def _diagnose_corpus(
        self,
        org_id: str,
        patient_id: Optional[str],
        constraints: Dict[str, Any],
    ) -> Dict[str, Any]:
        filter_dict = retrieval_filter(org_id, None, patient_id, constraints)
        try:
            db = get_database()
            chunk_count = await db.chunks.count_documents(filter_dict)
            embedded_count = await db.chunks.count_documents(
                {**filter_dict, "embedding": {"$exists": True, "$type": "array", "$ne": []}}
            )
            return {
                "chunk_count": chunk_count,
                "embedded_count": embedded_count,
                "index_exists": Path(settings.HNSW_INDEX_PATH).exists(),
            }
        except Exception as exc:  # noqa: BLE001
            logger.warning("Naive corpus diagnosis failed: %s", exc)
            return {
                "chunk_count": None,
                "embedded_count": None,
                "index_exists": Path(settings.HNSW_INDEX_PATH).exists(),
                "error": type(exc).__name__,
            }

    @staticmethod
    def _named_in_answer(answer: str, passages: Sequence[CandidatePassage]) -> List[CandidatePassage]:
        """Cite a retrieved passage only when the answer names its chunk id."""
        text = answer or ""
        return [passage for passage in passages if passage.chunk_id and passage.chunk_id in text]

    @staticmethod
    def _is_infrastructure_gap(diagnosis: Dict[str, Any], backend: str) -> bool:
        if backend == "dim_mismatch":
            return True
        chunk_count = diagnosis.get("chunk_count")
        embedded_count = diagnosis.get("embedded_count")
        if isinstance(chunk_count, int) and chunk_count > 0 and embedded_count == 0:
            return True
        return False

    @staticmethod
    def _infrastructure_answer(backend: str, diagnosis: Dict[str, Any]) -> str:
        chunks = diagnosis.get("chunk_count")
        embedded = diagnosis.get("embedded_count")
        if backend == "dim_mismatch":
            return (
                "Naive RAG did not retrieve any passages: stored embeddings do not match "
                "the active query embedding dimension. Rebuild embeddings and the ANN index "
                "with POST /api/v1/storage/embeddings/refresh then /api/v1/storage/index/build."
            )
        return (
            f"Naive RAG did not retrieve any passages: org has {chunks} chunks but "
            f"{embedded} embeddings. Ingest attaches vectors when the embedding client "
            "is reachable; otherwise call POST /api/v1/storage/embeddings/refresh and "
            "POST /api/v1/storage/index/build. This is not a valid naive-RAG run."
        )

    async def _respond(
        self,
        trace: AuditTrace,
        org_id: str,
        *,
        passages: List[CandidatePassage],
        ranked_passages: List[CandidatePassage],
        backend: str,
        answer: str,
        notes: str,
        started: float,
        embed_ms: float,
        retrieve_ms: float,
        generate_ms: float,
        degraded: Optional[Dict[str, bool]] = None,
        benchmark_artifact: Optional[AnswerArtifact] = None,
        decision: Optional[PolicyDecision] = None,
        abstained: bool = False,
    ) -> ChatResponse:
        answer = ensure_cds_language(answer) if answer else answer
        if answer and not abstained and not progress.deltas_sent():
            progress.delta(redact_phi_text(answer))
        if answer and not any(message.content == answer for message in trace.messages):
            trace.messages.append(AgentMessage(role="user", agent_id="naive_rag", content=trace.query))
            trace.messages.append(AgentMessage(role="assistant", agent_id="naive_rag", content=answer))
        decision = decision or PolicyDecision(passed=True, action=PolicyAction.ACCEPT, reason=notes)
        ledger = self._naive_ledger(passages)
        bundle = self.bundle_builder.build_bundle(
            passages,
            evidence_ledger=ledger,
            policy_decision=decision,
        )
        cited = self._named_in_answer(answer, passages)
        citations = [build_citation(passage) for passage in cited]
        provenance = AnswerProvenance(
            statements=[{"chunk_id": p.chunk_id, "use": "naive_context"} for p in cited],
            cited_chunk_ids=[p.chunk_id for p in cited],
        )
        timing = {
            "embed": round(embed_ms, 2),
            "retrieve": round(retrieve_ms, 2),
            "generate": round(generate_ms, 2),
            "total": round((time.perf_counter() - started) * 1000.0, 2),
        }
        if degraded:
            trace.degraded_mode.update(degraded)
        mode = dict(trace.degraded_mode)
        trace.evidence_bundle = bundle
        trace.evidence_ledger = ledger
        trace.policy_decisions.append(decision)
        trace.answer_provenance = provenance
        trace.final_answer = answer
        trace.citations = citations
        trace.timing_ms = timing
        trace.retrieval_backend = backend
        trace.completed_at = datetime.now(timezone.utc)
        try:
            await self.trace_repo.create(trace, org_id)
        except Exception as exc:  # noqa: BLE001
            logger.warning("Naive trace persist failed: %s", exc)
            mode["trace_persist"] = True
            trace.degraded_mode = mode
        return redact_public_chat(ChatResponse(
            session_id=trace.session_id,
            answer=answer,
            answer_artifact=benchmark_artifact or AnswerArtifact(
                content=answer,
                rendered_text=answer,
                cited_chunk_ids=[p.chunk_id for p in cited],
                abstained=abstained,
            ),
            evidence_bundle=bundle,
            safety_notes=notes,
            trace_id=trace.trace_id,
            degraded_mode=mode,
            uncertainty_level="high" if (degraded or not passages) else "ungated",
            citations=citations,
            policy_decision=decision,
            evidence_ledger=ledger,
            answer_provenance=provenance,
            medication_safety=trace.medication_safety,
            retrieval_traces=trace.retrieval_traces,
            pipeline=PIPELINE_ID,
            generator_profile=("cloud" if getattr(self.llm, "backend", "") == "foundry" else "medswin" if getattr(self.llm, "backend", "") == "medswin_local" else getattr(self.llm, "backend", "test")),
            ranked_evidence=self._document_rank(ranked_passages),
            retrieval_backend=backend,
            timing_ms=timing,
        ))

    @staticmethod
    def _document_rank(passages: List[CandidatePassage], depth: int = 20) -> List[RankedEvidenceItem]:
        by_doc: Dict[str, CandidatePassage] = {}
        for passage in passages:
            doc_id = str(passage.doc_id or passage.chunk_id)
            current = by_doc.get(doc_id)
            if current is None or (passage.dense_score or 0.0) > (current.dense_score or 0.0) or (
                (passage.dense_score or 0.0) == (current.dense_score or 0.0) and passage.chunk_id < current.chunk_id
            ):
                by_doc[doc_id] = passage
        ordered = sorted(by_doc.items(), key=lambda item: (-(item[1].dense_score or 0.0), item[0]))[:depth]
        return [
            RankedEvidenceItem(
                doc_id=doc_id,
                winning_chunk_id=passage.chunk_id,
                rank=index,
                score=float(passage.dense_score or 0.0),
                dense_score=passage.dense_score,
                source_type=passage.source_type,
            )
            for index, (doc_id, passage) in enumerate(ordered, start=1)
        ]

    def _naive_ledger(self, passages: List[CandidatePassage]) -> List[EvidenceLedgerEntry]:
        if not passages:
            return []
        for passage in passages:
            if passage.calibrated_score is None:
                passage.calibrated_score = passage.dense_score
            if passage.fusion_score is None:
                passage.fusion_score = passage.dense_score
        ledger = build_retrieval_ledger(passages, facets=[])
        for entry, passage in zip(ledger, passages):
            entry.agent_id = PIPELINE_ID
            entry.calibrated_relevance = passage.dense_score or 0.0
            entry.fusion_score = passage.dense_score or 0.0
            snippet = " ".join(lead_with_caution(passage.text or "").split())[:240]
            if snippet:
                entry.claims = [
                    EvidenceClaim(
                        facet="ungated",
                        claim=snippet,
                        chunk_id=passage.chunk_id,
                        confidence=passage.dense_score or 0.0,
                        calibrated_relevance=passage.dense_score or 0.0,
                        agent_id=PIPELINE_ID,
                    )
                ]
        return ledger
