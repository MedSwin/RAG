"""MedSwin orchestrator: MAC loop with evidence-sufficiency gate."""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from datetime import datetime
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from pymongo.errors import DuplicateKeyError

from app.agents.base import prioritize_passages
from app.agents.critic import ContradictionAgent
from app.agents.emr import EMRAgent
from app.agents.guideline import GuidelineAgent
from app.agents.quality import QualityAgent
from app.agents.safety import SafetyAgent
from app.agents.synthesis import UNGROUNDED_ANSWER, SynthesisAgent
from app.agents.weights import ReliabilityWeights
from app.core import progress, telemetry
from app.core.config import settings
from app.safety.deidentify import speak_of_the_patient
from app.safety.verifier import get_verifier
from app.medswin.abstain import ABSTENTION_OPENING, insufficient_answer
from app.safety.risk_scores import attach_computed_score, chart_texts_for_scores
from app.medswin.gate import EvidenceGate, has_identity
from app.medswin.search_question import search_question
from app.medswin.ledger import (
    adjudicate_contradictions,
    apply_claim_alignment,
    build_retrieval_ledger,
    audit_chunk_ids,
    caution_current_medicine,
    chart_contradictions,
    cited_caution_passages,
    detect_contradictions,
    filter_ledger,
    agent_claim_support,
    merge_agent_claims,
)
from app.medswin.topical import (
    question_in_scope,
    INTENT_EFFICACY,
    LITERATURE_CAVEAT,
    population_caveat,
    population_frame,
    query_intent,
    topic_query,
)
from app.retrieval.hints import expand_query
from app.retrieval.lexical import LexicalRetriever
from app.scoring.coverage import _QUALIFY, _ungoverned_caution
from app.medswin.normalize import QueryNormalizer
from app.medswin.packing import pack_bundle
from app.repositories.chunks import ChunkRepository
from app.repositories.sessions import SessionRepository
from app.repositories.traces import TraceRepository
from app.retrieval.hybrid import HybridRetriever
from app.schemas.enums import ClinicalScope, PipelineId, PolicyAction, SourceType
from app.schemas.evidence import AnswerArtifact, CandidatePassage, ContradictionLedger, EvidenceBundle, PolicyDecision, QuerySpec, RankedEvidenceItem
from app.schemas.facets import FacetMatrix
from app.schemas.sessions import Session
from app.schemas.traces import AgentMessage, AuditTrace, ChatResponse, ToolCall
from app.scoring.calibrate import get_calibration_store
from app.services.adapters.embedding import EmbeddingClient
from app.services.adapters.llm import LLMClient
from app.services.adapters.reranker import RerankerClient
from app.services.medswin.governance import build_citation, redact_phi_text, redact_public_chat
from app.safety.drug_rules import MedicationCheck, chart_allergies, check_medications, find_drugs
from app.safety import patient_text
from app.safety.untrusted import quote_untrusted

SEARCH_FAILED = "The evidence search failed, so no evidence was read. This is not a finding about the evidence."
CORPUS_EMPTY = "No evidence has been loaded for this organisation, so nothing was searched. This is not a finding about the evidence."
logger = logging.getLogger(__name__)
# A trace write that has not returned by now is abandoned and flagged, so a stalled database cannot
# hold a chat slot on the abstention or error path (REL-02).
TRACE_WRITE_TIMEOUT_S = 5.0


def merge_candidate_scores(existing: CandidatePassage, incoming: CandidatePassage) -> None:
    """Keep the strongest score seen for a passage across retrieve-more loops.

    A later loop rewrites the query. That rewrite can score a passage lower than the
    original question did. Replacing the earlier score then drops a passage that had
    already cleared inclusion, and the gate withholds an answer the first search found.
    A missing score is still filled; a later higher score still updates.
    """
    if existing.dense_score is None and incoming.dense_score is not None:
        existing.dense_score = incoming.dense_score
    if existing.lexical_score is None and incoming.lexical_score is not None:
        existing.lexical_score = incoming.lexical_score
    if incoming.rerank_score is not None:
        if existing.rerank_score is None or incoming.rerank_score > existing.rerank_score:
            existing.rerank_score = incoming.rerank_score
    if incoming.calibrated_score is not None:
        if existing.calibrated_score is None or incoming.calibrated_score > existing.calibrated_score:
            existing.calibrated_score = incoming.calibrated_score


CHART_UNAVAILABLE_LINE = (
    "MEDICATION CHECK INCOMPLETE: the patient chart could not be read, so the drug-allergy and "
    "interaction rules ran without the patient's medicines and allergies. Check the chart before acting."
)

_REMOVAL_TEXT = {
    "claim_verifier": "the claim verifier did not find it supported by the shown passages",
    "question_not_claim": "it repeated a question instead of answering it",
    "patient_risk_number": "it gave a risk figure that no source supplies, and no validated estimate was found",
}


def _ungrounded_reason(removed: list[dict] | None) -> str:
    """Why every answer sentence was removed, named from the checks that removed them.

    It once always said "named a dose or a drug", including when the claim verifier had removed the
    sentences, which sent a reader looking for a drug that was never there.
    """
    reasons = []
    for item in removed or []:
        text = _REMOVAL_TEXT.get(str(item.get("reason") or ""), "it named a dose or a drug that the evidence does not contain")
        if text not in reasons:
            reasons.append(text)
    if not reasons:
        reasons.append("it named a dose or a drug that the evidence does not contain")
    return "Every sentence of the model's answer was removed: " + "; ".join(reasons) + "."


def _generator_profile(client: LLMClient) -> str:
    return "cloud" if client.backend == "foundry" else "medswin" if client.backend == "medswin_local" else client.backend


@dataclass(frozen=True)
class PipelinePolicy:
    """Immutable behavior contract for the non-naive pipelines."""

    pipeline: PipelineId
    enable_query_normalization: bool
    enable_hybrid_retrieval: bool
    enable_reranker: bool
    enable_mac: bool
    enable_gate: bool
    enable_retrieve_more: bool
    enable_fusion: bool
    ranking_depth: int
    generation_token_budget: int


PIPELINE_POLICIES = {
    PipelineId.TWO_STAGE: PipelinePolicy(
        PipelineId.TWO_STAGE, True, True, True, False, True, True, True, 20, settings.TOKEN_BUDGET_B
    ),
    PipelineId.FULL: PipelinePolicy(
        PipelineId.FULL, True, True, True, True, True, True, True, 20, settings.TOKEN_BUDGET_B
    ),
}


def with_prior_turns(query: str, prior: List[tuple]) -> str:
    """Put earlier turns in front of a follow-up. A repeated question stays as asked."""
    kept = [(str(asked).strip(), str(answer or "").strip()) for asked, answer in prior if str(asked or "").strip()]
    kept = [(asked, answer) for asked, answer in kept if asked != (query or "").strip()]
    if not kept:
        return query
    lines = ["Earlier in this conversation:"]
    for asked, answer in kept[-3:]:
        lines.append(f"Clinician: {asked}")
        # A withheld turn's answer says only that nothing was found. Carried forward it swamps the follow-up.
        if answer and ABSTENTION_OPENING not in answer and UNGROUNDED_ANSWER not in answer:
            lines.append(f"Answer: {answer[:500]}")
    lines.append(f"Follow-up: {query}")
    return "\n".join(lines)


async def follow_up_for_model(
    trace_repo, query: str, session_id: str, org_id: str, user_id: str, asked: Optional[List[str]] = None
) -> str:
    """The question with its earlier turns, every part de-identified as a hosted model may see it.

    Stored turns keep names and places, so they are patient text like the question itself (ADR 0007).
    """
    try:
        traces = await trace_repo.get_by_session_id(session_id, org_id, user_id, limit=6)
    except Exception as exc:  # noqa: BLE001 - a missing history must not block the question
        logger.warning("Conversation history unavailable: %s", type(exc).__name__)
        traces = []
    prior = [
        (str(item.get("query") or ""), str(item.get("final_answer") or item.get("answer") or ""))
        for item in reversed(traces or [])
        if isinstance(item, dict)
    ]
    # The medication rules run on this machine and read what the clinician said earlier, never what a
    # model answered: a drug an answer mentioned is not one the patient takes.
    if asked is not None:
        questions = [question for question, _ in prior]
        everything = getattr(trace_repo, "get_session_questions", None)
        if everything:
            try:
                questions = list(reversed(await everything(session_id, org_id, user_id)))
            except Exception as exc:  # noqa: BLE001 - the latest turns are still checked
                logger.warning("Full conversation history unavailable: %s", type(exc).__name__)
        asked.extend(question for question in questions if question.strip())
    patient_text.remember(query, *(part for turn in prior for part in turn))
    clean = patient_text.patient_text_for_model
    return speak_of_the_patient(with_prior_turns(clean(query), [(clean(asked), clean(answer)) for asked, answer in prior]))


async def apply_medication_rules(
    chunk_repo,
    query: str,
    answer: str,
    patient_id: Optional[str],
    org_id: str,
    trace: AuditTrace,
    degraded: Optional[Dict[str, bool]] = None,
    check_text: Optional[str] = None,
) -> tuple:
    """Run the fixed rule table and lead the answer with any alert it raises."""
    chart = await _chart_texts(chunk_repo, patient_id, org_id)
    chart_unavailable = chart is None
    check = run_medication_check(query, check_text or answer, chart or [])
    trace.medication_safety = {
        **check.as_dict(),
        "chart_unavailable": chart_unavailable,
        # How many chart passages were found for the patient; 0 for a mistyped or empty ID (UI audit F7).
        "chart_passages": len(chart or []),
    }
    trace.tool_calls.append(
        ToolCall(
            tool_name="safety.medication_rules",
            parameters={"current": check.current, "proposed": check.proposed},
            result={"alerts": [alert.rule_id for alert in check.alerts], "chart_unavailable": chart_unavailable},
        )
    )
    lines = medication_alert_lines(check)
    if chart_unavailable:
        if degraded is not None:
            degraded["medication_rules"] = True
        lines = [CHART_UNAVAILABLE_LINE, *lines]
    if lines:
        answer = "\n".join(lines) + "\n\n" + answer
    return answer, check


async def _chart_texts(chunk_repo, patient_id: Optional[str], org_id: str) -> Optional[List[str]]:
    """Return recent chart text for the medication rules, or None when the chart could not be read.

    None is not the same as an empty chart: the rules then ran without the patient's medicines
    and allergies, and the caller must say so rather than present the answer as checked.
    """
    if not patient_id:
        return []
    try:
        chunks = await chunk_repo.get_by_patient_id(
            patient_id,
            org_id,
            source_type=SourceType.EMR.value,
            limit=_MEDICATION_CHART_LIMIT,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Chart lookup for medication rules failed: %s", type(exc).__name__)
        return None
    return [str(chunk.get("text") or chunk.get("content") or "") for chunk in chunks]


async def _resume_or_create_session(
    repo,
    session_id: str,
    user_id: str,
    org_id: str,
    patient_id: Optional[str] = None,
) -> str:
    """Keep a session only when this user and this patient already own it."""
    requested = (patient_id or "").strip() or None
    updated = await repo.update_last_active(session_id, org_id, user_id=user_id)
    getter = getattr(repo, "get_by_id", None)
    existing = await getter(session_id, org_id) if getter else None
    if not isinstance(existing, dict):
        existing = None
    owner = existing.get("user_id") if existing else None
    stored = (existing.get("patient_id") or "").strip() or None if existing else None
    owns = bool(updated) or (existing is not None and owner == user_id)
    if owns and existing is None:
        return session_id
    if owns and stored == requested:
        return session_id
    if owns and stored is None and requested:
        claim = getattr(repo, "claim_patient", None)
        if claim is None:
            existing["patient_id"] = requested
            return session_id
        if await claim(session_id, org_id, user_id, requested):
            return session_id
    if existing is not None:
        session_id = str(uuid.uuid4())
    try:
        await repo.create(
            Session(session_id=session_id, user_id=user_id, org_id=org_id, patient_id=requested),
            org_id,
        )
    except DuplicateKeyError:
        raced = await getter(session_id, org_id) if getter else None
        if isinstance(raced, dict):
            raced_owner = raced.get("user_id")
            raced_patient = (raced.get("patient_id") or "").strip() or None
            if raced_owner == user_id and raced_patient == requested:
                return session_id
        session_id = str(uuid.uuid4())
        await repo.create(
            Session(session_id=session_id, user_id=user_id, org_id=org_id, patient_id=requested),
            org_id,
        )
    return session_id


def _hint_signature(hints: Optional[Dict[str, Any]]) -> tuple:
    hints = hints or {}
    missing = hints.get("missing_facets") or []
    return (
        tuple(missing),
        hints.get("focus_source"),
        bool(hints.get("exclusive_source")),
        bool(hints.get("contradiction_review")),
        bool(hints.get("safety_search")),
    )


def retrieve_stall_action(
    *,
    iteration: int,
    max_loops: int,
    hints: Optional[Dict[str, Any]],
    next_hints: Optional[Dict[str, Any]],
    wants_more: bool,
) -> str:
    """Continue only when the next retrieve would use a different hint."""
    if wants_more and iteration + 1 < max_loops and _hint_signature(next_hints) != _hint_signature(hints):
        return "continue"
    return "abstain"


def _name_retrieval_backend(retrieval_trace) -> str:
    """Name the retriever that produced this loop. The name is not a score."""
    if retrieval_trace.error:
        return "error"
    if retrieval_trace.dense_count and retrieval_trace.lexical_count:
        return "hybrid"
    if retrieval_trace.dense_count:
        return "dense"
    if retrieval_trace.lexical_count:
        return "lexical"
    return "empty"


def _source_filter_for_hints(
    pinned: Optional[SourceType],
    hints: Optional[Dict[str, Any]],
) -> Optional[SourceType]:
    """Let a safety or chart hint override a guideline-only pin for one loop."""
    focus = str((hints or {}).get("focus_source") or "")
    if focus in {item.value for item in SourceType}:
        return SourceType(focus)
    return pinned


_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
_CAUTION_KEEP = 16


def _note_priority(text: str) -> bool:
    """True for a caution or a qualifier the gate already treats as a limit."""
    return _ungoverned_caution(text) or bool(_QUALIFY.search(text or ""))


def _caution_window(words: List[str], room: int) -> List[str]:
    """Keep the caution when it sits past the start of a long note."""
    if room <= 0 or not words:
        return []
    anchor = 0
    for index, _word in enumerate(words):
        start = max(0, index - 5)
        if _note_priority(" ".join(words[start:index + 1])):
            anchor = index
            break
    begin = max(0, anchor - max(0, room - 8))
    if begin + room > len(words):
        begin = max(0, len(words) - room)
    return words[begin:begin + room]


def _drop_repeated_caution_bits(bits: List[str]) -> tuple:
    """Keep the first warning for a drug. Drop a later copy of that warning."""
    from app.medswin.ledger import intervention_tokens

    kept: List[str] = []
    seen: set = set()
    for bit in bits:
        drugs = set(intervention_tokens(bit))
        if drugs and drugs <= seen:
            continue
        kept.append(bit)
        seen |= drugs
    used = sum(len(bit.split()) for bit in kept)
    return kept, used


def _fit_row(text: str, allowance: int) -> List[str]:
    """Keep a caution sentence before the leading words of a long note."""
    words = text.split()
    if allowance <= 0 or not words:
        return []
    if len(words) <= allowance:
        return words
    sentences = [part.strip() for part in _SENTENCE_SPLIT.split(text) if part.strip()] or [text]
    from app.medswin.ledger import dose_span, intervention_tokens
    from app.retrieval.lexical import LexicalRetriever

    caution_indexes = [index for index, sentence in enumerate(sentences) if _note_priority(sentence)]
    dose_bits: List[str] = []
    for sentence in sentences:
        if _note_priority(sentence):
            continue
        span = dose_span(sentence)
        if span:
            dose_bits.append(span)
    caution_bits: List[str] = []
    used = 0
    remaining = set(caution_indexes)
    for index in caution_indexes:
        remaining.discard(index)
        piece = sentences[index].split()
        span_words = piece
        if len(piece) > _CAUTION_KEEP or remaining:
            span_words = LexicalRetriever._caution_span(sentences[index]).split() or piece
        if len(piece) > _CAUTION_KEEP:
            window = _caution_window(piece, _CAUTION_KEEP)
            span_drugs = intervention_tokens(" ".join(span_words))
            window_drugs = intervention_tokens(" ".join(window))
            piece = span_words if span_drugs - window_drugs else window
        elif remaining and len(span_words) < len(piece):
            piece = span_words
        if used + len(piece) > allowance:
            caution_bits, used = _drop_repeated_caution_bits(caution_bits)
        room = allowance - used
        if len(piece) > room:
            piece = span_words if len(span_words) <= room else piece[:room]
        if not piece or used + len(piece) > allowance:
            continue
        caution_bits.append(" ".join(piece))
        used += len(piece)
    for bit in dose_bits:
        bit_words = bit.split()
        if not bit_words or used + len(bit_words) > allowance:
            break
        caution_bits.append(bit)
        used += len(bit_words)
    prefix = words[:allowance]
    if caution_bits and all(bit in " ".join(prefix) for bit in caution_bits):
        return prefix
    leading = words[: max(0, allowance - used)]
    return f"{' '.join(caution_bits)} {' '.join(leading)}".split()[:allowance]


def _patient_chart(retrieval_query: str) -> str:
    """Return the chart synopsis stored on the retrieval query."""
    marker = "Patient retrieval context:\n"
    raw = retrieval_query or ""
    index = raw.find(marker)
    if index < 0:
        return ""
    return raw[index + len(marker):].strip()


def _model_question(question: str, retrieval_query: str) -> str:
    """Give the model the chart synopsis. The chart is not a citable passage."""
    chart = quote_untrusted(_patient_chart(retrieval_query))
    if not chart:
        return question
    return (
        f"{question}\n\nPatient chart:\n{chart}\n"
        "The patient chart is context. Cite only a chunk_id from the evidence."
    )


def _specialist_candidates(ranked: List, limit: int = 40) -> List:
    """Show specialists the ranked cautions, not the first retrieved rows."""
    from app.agents.base import _make_room_for_new_drug

    kept = []
    for item in prioritize_passages(list(ranked)):
        if len(kept) >= limit:
            kept = [
                part[0]
                for part in _make_room_for_new_drug(
                    [(part,) for part in kept],
                    lambda part: part[0].text or "",
                    item.text or "",
                    True,
                )
            ]
        if len(kept) >= limit:
            continue
        kept.append(item)
    return kept


def rejected_chunk_ids(candidates: List, selected_ids: set, limit: int = 50) -> List[str]:
    """List dropped passages. Put a caution ahead of filler."""
    from app.agents.base import _make_room_for_new_drug

    rejected = [item for item in candidates if item.chunk_id not in selected_ids]
    kept = []
    for item in prioritize_passages(rejected):
        if len(kept) >= limit:
            kept = [
                part[0]
                for part in _make_room_for_new_drug(
                    [(part,) for part in kept],
                    lambda part: part[0].text or "",
                    item.text or "",
                    True,
                )
            ]
        if len(kept) >= limit:
            continue
        kept.append(item)
    return [item.chunk_id for item in kept]


def _chart_synopsis(chunks: List, budget: int = 140) -> str:
    """Keep a share of each recent chart row inside the word budget."""
    rows = []
    for chunk in chunks[:3]:
        text = " ".join(str(chunk.get("text") or chunk.get("content") or "").split())
        if text:
            rows.append(text)
    if not rows:
        return ""
    share = max(1, budget // len(rows))
    leftover = budget
    parts: List[str] = []
    for index, text in enumerate(rows):
        reserved = share * (len(rows) - index - 1)
        allowance = max(0, leftover - reserved)
        taken = _fit_row(text, allowance)
        leftover -= len(taken)
        if taken:
            parts.append(" ".join(taken))
    return " ".join(parts)


_MEDICATION_CHART_LIMIT = 20


def chart_conflict_lines(contradictions) -> List[str]:
    """One line for each current medicine that met a conflict and was answered, not refused.

    The pair may be a contraindication or only a stated preference for another drug, so the line
    does not call it a safety warning.
    """
    medicines = sorted({pair.current_medicine for pair in contradictions or [] if pair.current_medicine and not pair.resolved})
    return [
        f"Chart conflict: the chart lists {medicine} as a current medicine, and the evidence raises a conflict or "
        "caution about it. Check the cited evidence before it is continued."
        for medicine in medicines
    ]


def lead_with_chart_conflicts(answer: str, contradictions) -> str:
    lines = chart_conflict_lines(contradictions)
    return "\n".join(lines) + "\n\n" + answer if lines else answer


def medication_alert_lines(check: Optional[MedicationCheck]) -> List[str]:
    """One sentence per critical or warning alert, for the top of the answer."""
    lines: List[str] = []
    for alert in (check.alerts if check else []):
        if alert.indicator not in {"critical", "warning"}:
            continue
        first, second = alert.drugs
        if alert.kind == "allergy":
            lines.append(f"Medication rule alert: {second} is in the same class as the recorded {first} allergy.")
        elif alert.tier == "contraindicated":
            lines.append(f"Medication rule alert: do not co-prescribe {first} with {second} ({alert.rule_id}).")
        else:
            lines.append(f"Medication rule alert: {first} with {second} needs review ({alert.rule_id}).")
    return lines


def run_medication_check(
    query: str,
    answer: str,
    chart_texts: List[str],
) -> MedicationCheck:
    """Check drugs the answer names against the chart, the question, and the allergies either one states."""
    chart = "\n".join(chart_texts)
    current = list(dict.fromkeys(find_drugs(chart) + find_drugs(query)))
    # A drug the answer names is a proposal even when the question named it
    # first ("Can I start sumatriptan with phenelzine?").
    proposed = find_drugs(answer, proposing=True)
    allergies = chart_allergies(f"{chart}\n{query}")
    return check_medications(current, proposed, allergies)


class MedSwinOrchestrator:
    """Centralized orchestrator-mediated multi-agent CDSS runtime."""

    def __init__(
        self,
        embedding_client: Optional[EmbeddingClient] = None,
        reranker_client: Optional[RerankerClient] = None,
        pipeline: PipelineId = PipelineId.FULL,
    ):
        if pipeline not in PIPELINE_POLICIES:
            raise ValueError(f"MedSwinOrchestrator only supports two-stage/full, got {pipeline}")
        self.policy = PIPELINE_POLICIES[pipeline]
        self.pipeline = pipeline
        cloud_model = settings.CLOUD_MODEL if settings.CLOUD_MODE else None
        self.supervisor = LLMClient(settings.active_llm_url(settings.SUPERVISOR_URL), model=cloud_model)
        self.emr_llm = self.guideline_llm = self.safety_llm = None
        self.quality_llm = self.critic_llm = None

        self.embedding_client = embedding_client or EmbeddingClient(settings.active_embedding_url())
        self.reranker_client = reranker_client or RerankerClient(settings.active_reranker_url())
        self.retriever = HybridRetriever(reranker_client=self.reranker_client)
        self.gate = EvidenceGate()
        self.normalizer = QueryNormalizer(self.supervisor)
        self.weights = ReliabilityWeights()
        self.calibration = get_calibration_store()

        self.emr_agent = self.guideline_agent = self.safety_agent = None
        self.quality_agent = self.critic_agent = None
        if self.policy.enable_mac:
            self.emr_llm = LLMClient(settings.active_llm_url(settings.AGENT2_URL), model=cloud_model)
            self.guideline_llm = LLMClient(settings.active_llm_url(settings.AGENT3_URL), model=cloud_model)
            self.safety_llm = LLMClient(settings.active_llm_url(settings.AGENT1_URL), model=cloud_model)
            self.quality_llm = LLMClient(settings.active_llm_url(settings.SUPERVISOR_URL), model=cloud_model)
            self.critic_llm = LLMClient(settings.active_llm_url(settings.SUPERVISOR_URL), model=cloud_model)
            self.emr_agent = EMRAgent(self.emr_llm)
            self.guideline_agent = GuidelineAgent(self.guideline_llm)
            self.safety_agent = SafetyAgent(self.safety_llm)
            self.quality_agent = QualityAgent(self.quality_llm)
            self.critic_agent = ContradictionAgent(self.critic_llm)
        self.synthesis_agent = SynthesisAgent(self.supervisor)

        self.chunk_repo = ChunkRepository()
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
                session_id = await _resume_or_create_session(
                    self.session_repo, session_id, user_id, org_id, requested
                )
        except Exception as exc:  # noqa: BLE001
            logger.error("Session persistence failed: %s", exc)
            degraded["session"] = True
            session_id = session_id or str(uuid.uuid4())
        return session_id

    async def _corpus_is_empty(self, org_id: str) -> bool:
        """True only when the database confirms the organisation has no stored passages at all."""
        try:
            from app.core.database import get_database

            return await get_database().chunks.count_documents({"org_id": org_id}, limit=1) == 0
        except Exception as exc:  # noqa: BLE001
            logger.warning("Corpus count failed: %s", type(exc).__name__)
            return False

    async def _persist_trace(self, trace: AuditTrace, org_id: str, degraded: Dict[str, bool]) -> None:
        """Store the audit trace. A database failure does not replace the answer."""
        try:
            trace.release = telemetry.release_stamp()
            await asyncio.wait_for(self.trace_repo.create(trace, org_id), TRACE_WRITE_TIMEOUT_S)
        except Exception as exc:  # noqa: BLE001
            logger.error("Trace persistence failed: %s", exc)
            degraded["trace"] = True

    async def chat(
        self,
        query: str,
        user_id: str,
        org_id: str,
        session_id: Optional[str] = None,
        patient_id: Optional[str] = None,
        constraints: Optional[Dict[str, Any]] = None,
        benchmark: Optional[Dict[str, Any]] = None,
        hook_instance: Optional[str] = None,
    ) -> ChatResponse:
        started = time.perf_counter()
        trace_id = str(uuid.uuid4())
        degraded: Dict[str, bool] = {}
        if not self.calibration.loaded:
            degraded["calibration"] = True
        session_id = await self._open_session(session_id, user_id, org_id, degraded, patient_id)

        trace = AuditTrace(
            trace_id=trace_id,
            session_id=session_id,
            user_id=user_id,
            org_id=org_id,
            query=query,
            patient_id=patient_id,
            pipeline=self.pipeline,
            generator_profile=_generator_profile(self.supervisor),
            generator_model=getattr(self.supervisor, "model", None) or None,
            hook_instance=(hook_instance or "").strip() or None,
        )
        query = redact_phi_text(query)
        ranked_evidence: List[RankedEvidenceItem] = []

        # Every request ends within its budget (agentic audit M5, story S-budget-1). On expiry the
        # awaited model call is cancelled and the request ends in the typed abstention below.
        clinician_query = query
        earlier: List[str] = []
        budget = float(settings.CHAT_DEADLINE_S or 0)
        try:
            async with asyncio.timeout(budget if budget > 0 else None):
                # Before the first model call. The fixed medication rules keep the clinician's own wording,
                # because a removed stop date would change what they find.
                await patient_text.start(getattr(self.supervisor, "backend", ""), patient_id, org_id, self.chunk_repo)
                query = await follow_up_for_model(self.trace_repo, query, session_id, org_id, user_id, earlier)
                said = "\n".join([clinician_query, *earlier])  # every drug the clinician has named is under consideration
                normalize_started = time.perf_counter()
                query_spec = await self.normalizer.normalize(query, trace)
                trace.timing_ms["normalize"] = round((time.perf_counter() - normalize_started) * 1000.0, 2)
                facets = self.normalizer.build_facets(query, query_spec, constraints, patient_id)
                query_spec.facets = facets
                # The output boundary comes from the caller or configuration, never from the
                # normalising model, which could otherwise label a clinician answer patient advice.
                try:
                    query_spec.clinical_scope = ClinicalScope(
                        (constraints or {}).get("clinical_scope") or settings.DEFAULT_CLINICAL_SCOPE
                    )
                except ValueError:
                    query_spec.clinical_scope = ClinicalScope.CLINICIAN_CDS

                progress.status("searching")
                retrieve_started = time.perf_counter()
                evidence_bundle, final_check = await self._retrieve_with_sufficiency(
                    query=query,
                    query_spec=query_spec,
                    org_id=org_id,
                    patient_id=patient_id,
                    constraints=constraints or {},
                    trace=trace,
                    ranked_out=ranked_evidence,
                )
                trace.timing_ms["retrieve_gate"] = round((time.perf_counter() - retrieve_started) * 1000.0, 2)

                decision = evidence_bundle.policy_decision
                # When every search pass failed and nothing was found, no evidence was read: that is a
                # system failure, not a finding that the evidence is insufficient. A pass that ran and
                # found nothing usable keeps this an ordinary abstention, with the failure as a limitation.
                search_failed = (
                    bool(trace.retrieval_traces)
                    and all(item.error for item in trace.retrieval_traces)
                    and not evidence_bundle.passages
                )
                corpus_empty = not evidence_bundle.passages and not search_failed and await self._corpus_is_empty(org_id)
                facet_matrix = FacetMatrix(
                    query=query,
                    iteration=final_check.iteration if final_check else 0,
                    rows=evidence_bundle.facet_coverage,
                )
                contradiction_ledger = ContradictionLedger(
                    pairs=evidence_bundle.contradictions,
                    unresolved_high=sum(
                        1 for p in evidence_bundle.contradictions if p.severity == "high" and not p.resolved
                    ),
                )
                if search_failed or corpus_empty:
                    decision = PolicyDecision(
                        passed=False,
                        action=PolicyAction.INSUFFICIENT_EVIDENCE,
                        reason=SEARCH_FAILED if search_failed else CORPUS_EMPTY,
                        missing_facets=[],
                    )
                    evidence_bundle.policy_decision = decision
                    trace.policy_decisions.append(decision)
                    trace.error_type = "EvidenceSearchFailed" if search_failed else "NoEvidenceLoaded"
                elif decision is None or (decision.passed and not evidence_bundle.passages):
                    decision = PolicyDecision(
                        passed=False,
                        action=PolicyAction.INSUFFICIENT_EVIDENCE,
                        reason="Evidence state is empty or missing a sufficiency decision.",
                        missing_facets=[facet.name for facet in query_spec.facets if facet.required],
                    )
                    evidence_bundle.policy_decision = decision
                    trace.policy_decisions.append(decision)
                sufficiency_decision = self.gate.to_sufficiency_decision(decision)
                trace.facet_matrix = facet_matrix
                trace.contradiction_ledger = contradiction_ledger
                trace.sufficiency_decision = sufficiency_decision
                trace.evidence_bundle = evidence_bundle
                trace.facet_coverage = evidence_bundle.facet_coverage
                trace.contradictions = evidence_bundle.contradictions
                trace.evidence_ledger = evidence_bundle.evidence_ledger
                if any(item.error for item in trace.retrieval_traces):
                    degraded["retrieval"] = True
                if any(item.error for item in trace.rerank_traces):
                    # Candidates kept their first-stage order, so the relevance check did not run.
                    degraded["rerank"] = True
                if corpus_empty:
                    degraded["empty_corpus"] = True
                if search_failed or corpus_empty:
                    degraded["error"] = True
                degraded.update({name: True for name, on in trace.degraded_mode.items() if on})
                trace.degraded_mode = degraded

                if not decision.passed:
                    answer = decision.reason if search_failed or corpus_empty else insufficient_answer(
                        query, decision, evidence_bundle.facet_coverage, evidence_bundle.passages
                    )
                    attached = attach_computed_score(
                        {"answer": answer, "insufficient_evidence": True},
                        query,
                        chart_texts_for_scores(query, []),
                    )
                    answer = str(attached.get("answer") or answer)
                    # Alerts stay even when the evidence answer is withheld: the question may already
                    # name a dangerous pair.
                    answer, _medication_check = await self._apply_medication_rules(
                        said,
                        answer,
                        patient_id,
                        org_id,
                        trace,
                        degraded,
                        check_text=f"{said}\n{answer}",
                    )
                    answer = lead_with_chart_conflicts(answer, evidence_bundle.contradictions)
                    citations = self._citations(evidence_bundle)
                    trace.completed_at = datetime.utcnow()
                    trace.final_answer = answer
                    trace.citations = citations
                    trace.timing_ms["total"] = round((time.perf_counter() - started) * 1000.0, 2)
                    await self._persist_trace(trace, org_id, degraded)
                    return redact_public_chat(ChatResponse(
                        session_id=session_id,
                        answer=answer,
                        answer_artifact=AnswerArtifact(content="", rendered_text=answer, exact_answer=None, ideal_answer="" if benchmark else None, cited_chunk_ids=[c["chunk_id"] for c in citations], abstained=True),
                        evidence_bundle=evidence_bundle,
                        safety_notes=decision.reason,
                        trace_id=trace_id,
                        degraded_mode=degraded,
                        uncertainty_level="high",
                        citations=citations,
                        policy_decision=decision,
                        facet_coverage=evidence_bundle.facet_coverage,
                        contradictions=evidence_bundle.contradictions,
                        evidence_ledger=evidence_bundle.evidence_ledger,
                        sufficiency_decision=sufficiency_decision,
                        facet_matrix=facet_matrix,
                        contradiction_ledger=contradiction_ledger,
                        medication_safety=trace.medication_safety,
                        retrieval_traces=trace.retrieval_traces,
                        rerank_traces=trace.rerank_traces,
                        pipeline=self.pipeline,
                        generator_profile=_generator_profile(self.supervisor),
                        ranked_evidence=ranked_evidence,
                        retrieval_backend=trace.retrieval_backend,
                        timing_ms=trace.timing_ms,
                    ))

                progress.status("writing")
                synthesis_started = time.perf_counter()
                answer, provenance, answer_artifact = await self.synthesis_agent.synthesize_with_artifact(
                    _model_question(query, trace.retrieval_query or ""),
                    evidence_bundle,
                    facet_coverage=evidence_bundle.facet_coverage,
                    safety_notes=[n for n in [decision.reason if decision else None] if n],
                    benchmark=bool(benchmark),
                )
                trace.timing_ms["synthesis"] = round((time.perf_counter() - synthesis_started) * 1000.0, 2)
                # Model steps inside synthesis leave a record in the stored trace (agentic audit M3).
                decided = answer_artifact.decision_check
                if decided:
                    # decision.yes_no records a call to the hosted decider (ADR 0006); a verdict that was
                    # never sent out (patient-specific, or the check off) is recorded under its own name.
                    name = "decision.not_checked" if decided.get("status") == "not_checked" else "decision.yes_no"
                    trace.tool_calls.append(ToolCall(tool_name=name, parameters={}, result=decided))
                    if decided.get("status") == "error":
                        degraded["decision"] = True
                generation = answer_artifact.generation
                if generation:
                    trace.tool_calls.append(ToolCall(tool_name="model.answer", parameters={}, result=generation))
                    if (
                        generation.get("finish_reason") in ("length", "time")
                        or generation.get("schema_constrained") is False
                        or generation.get("response_format_dropped")
                    ):
                        degraded["generation"] = True
                premise = answer_artifact.premise_check
                if premise:
                    trace.tool_calls.append(ToolCall(tool_name="agent.premise", parameters={}, result=premise))
                    if premise.get("status") in ("error", "invalid"):
                        degraded["premise"] = True
                if provenance.unsupported_claims:
                    degraded["grounding"] = True
                if settings.CLAIM_VERIFIER_ENABLED and not answer_artifact.abstained and not get_verifier().available:
                    # Switched on but missing or failed to load: the answer went out without claim checks.
                    degraded["unverified"] = True
                if answer_artifact.abstained and decision.passed:
                    degraded["synthesis"] = True
                    ungrounded = bool(provenance.unsupported_claims) and answer_artifact.content == UNGROUNDED_ANSWER
                    decision = PolicyDecision(
                        passed=False,
                        action=PolicyAction.INSUFFICIENT_EVIDENCE,
                        reason=(
                            "The evidence gate accepted the passages. "
                            + (
                                _ungrounded_reason(provenance.unsupported_claims)
                                if ungrounded
                                else "The model judged the retrieved evidence insufficient to answer fully."
                                if answer_artifact.content.strip()
                                else "The model did not return a structured clinical answer."
                            )
                        ),
                        missing_facets=[],
                    )
                    trace.policy_decisions.append(decision)
                    evidence_bundle.policy_decision = decision
                    sufficiency_decision = self.gate.to_sufficiency_decision(decision)
                    trace.sufficiency_decision = sufficiency_decision
                medication_check = None
                answer, medication_check = await self._apply_medication_rules(
                    said,
                    answer,
                    patient_id,
                    org_id,
                    trace,
                    degraded,
                    check_text=f"{said}\n{answer}",
                )
                if medication_check.alerts or degraded.get("medication_rules"):
                    answer_artifact.rendered_text = answer
                if chart_conflict_lines(evidence_bundle.contradictions):
                    answer = lead_with_chart_conflicts(answer, evidence_bundle.contradictions)
                    answer_artifact.rendered_text = answer
                if (
                    not answer_artifact.abstained
                    and settings.TOPICAL_GATE_ENABLED
                    and query_intent(query, patient_id, constraints) == INTENT_EFFICACY
                    and not any(p.source_type in (SourceType.CPG, SourceType.SAFETY) for p in evidence_bundle.passages)
                ):
                    answer = f"{LITERATURE_CAVEAT}\n\n{answer}"
                    answer_artifact.rendered_text = answer
                    trace.tool_calls.append(
                        ToolCall(tool_name="policy.literature_caveat", parameters={}, result={"applied": True})
                    )
                frame = population_frame(query) if not answer_artifact.abstained else None
                if frame:
                    answer = f"{population_caveat(frame)}\n\n{answer}"
                    answer_artifact.rendered_text = answer
                    trace.tool_calls.append(
                        ToolCall(tool_name="policy.population_caveat", parameters={"frame": frame}, result={"applied": True})
                    )
                if not answer_artifact.abstained and not progress.deltas_sent():
                    # Answer text is sent only after the claim check and the medication rules.
                    progress.delta(redact_phi_text(answer))
                citations = self._citations(evidence_bundle)
                trace.answer_provenance = provenance
                trace.completed_at = datetime.utcnow()
                trace.final_answer = answer
                trace.citations = citations
                trace.timing_ms["total"] = round((time.perf_counter() - started) * 1000.0, 2)
                await self._persist_trace(trace, org_id, degraded)
                return redact_public_chat(ChatResponse(
                    session_id=session_id,
                    answer=answer,
                    answer_artifact=answer_artifact,
                    evidence_bundle=evidence_bundle,
                    safety_notes=None,
                    trace_id=trace_id,
                    degraded_mode=degraded,
                    uncertainty_level="high" if degraded.get("synthesis") else "medium",
                    citations=citations,
                    policy_decision=decision,
                    facet_coverage=evidence_bundle.facet_coverage,
                    contradictions=evidence_bundle.contradictions,
                    evidence_ledger=evidence_bundle.evidence_ledger,
                    sufficiency_decision=sufficiency_decision,
                    facet_matrix=facet_matrix,
                    contradiction_ledger=contradiction_ledger,
                    answer_provenance=provenance,
                    medication_safety=(trace.medication_safety or medication_check.as_dict()) if medication_check else None,
                    retrieval_traces=trace.retrieval_traces,
                    rerank_traces=trace.rerank_traces,
                    pipeline=self.pipeline,
                    generator_profile=_generator_profile(self.supervisor),
                    ranked_evidence=ranked_evidence,
                    retrieval_backend=trace.retrieval_backend,
                    timing_ms=trace.timing_ms,
                ))
        except Exception as exc:  # noqa: BLE001
            timed_out = isinstance(exc, TimeoutError) and budget > 0
            if timed_out:
                logger.warning("Request %s passed its %.0f s budget; ending it in an abstention", trace_id, budget)
                degraded["deadline"] = True
            else:
                logger.error("Orchestration failed: %s", exc, exc_info=True)
            degraded["error"] = True
            failure = (
                "The evidence check did not finish within the time allowed, so no answer is given."
                if timed_out
                else "The evidence check failed before a decision was recorded."
            )
            decision = PolicyDecision(
                passed=False,
                action=PolicyAction.INSUFFICIENT_EVIDENCE,
                reason=failure,
                missing_facets=[],
            )
            trace.policy_decisions.append(decision)
            # A dangerous pair the question names is still worth saying when nothing else can be.
            answer = failure
            try:
                answer, _check = await self._apply_medication_rules(
                    "\n".join([clinician_query, *earlier]), failure, patient_id, org_id, trace, degraded,
                    check_text="\n".join([clinician_query, *earlier])
                )
            except Exception as check_exc:  # noqa: BLE001
                logger.warning("Medication rules failed after a failed request: %s", type(check_exc).__name__)
                degraded["medication_rules"] = True
            trace.final_answer = answer
            trace.error_type = type(exc).__name__
            trace.completed_at = datetime.utcnow()
            trace.degraded_mode = degraded
            trace.timing_ms["total"] = round((time.perf_counter() - started) * 1000.0, 2)
            await self._persist_trace(trace, org_id, degraded)
            return redact_public_chat(ChatResponse(
                session_id=session_id,
                answer=answer,
                medication_safety=trace.medication_safety,
                answer_artifact=AnswerArtifact(
                    content="",
                    rendered_text=answer,
                    abstained=True,
                ),
                evidence_bundle=EvidenceBundle(
                    passages=[], total_tokens=0, cpg_count=0, emr_count=0, lit_count=0, safety_count=0
                ),
                trace_id=trace_id,
                degraded_mode=degraded,
                policy_decision=decision,
                citations=[],
                uncertainty_level="high",
                pipeline=self.pipeline,
                generator_profile=_generator_profile(self.supervisor),
                ranked_evidence=ranked_evidence,
                retrieval_backend=trace.retrieval_backend,
                timing_ms=trace.timing_ms,
            ))

    async def _apply_medication_rules(
        self,
        query: str,
        answer: str,
        patient_id: Optional[str],
        org_id: str,
        trace: AuditTrace,
        degraded: Optional[Dict[str, bool]] = None,
        check_text: Optional[str] = None,
    ) -> tuple:
        return await apply_medication_rules(
            self.chunk_repo, query, answer, patient_id, org_id, trace, degraded, check_text
        )

    async def _patient_query(
        self,
        query: str,
        org_id: str,
        patient_id: Optional[str],
        constraints: Dict[str, Any],
        trace: AuditTrace,
    ) -> str:
        def remember(value: str) -> str:
            redacted = redact_phi_text(value)
            trace.retrieval_query = redacted
            return redacted

        if not patient_id or constraints.get("disable_patient_retrieval_context"):
            return remember(query)
        try:
            chunks = await self.chunk_repo.get_by_patient_id(
                patient_id,
                org_id,
                source_type=SourceType.EMR.value,
                limit=3,
            )
        except Exception as exc:  # noqa: BLE001
            # The answer is then general, not for this patient: flag it so the response says so.
            logger.warning("Patient retrieval-context lookup failed: %s", type(exc).__name__)
            trace.degraded_mode["patient_context"] = True
            trace.tool_calls.append(
                ToolCall(tool_name="emr.patient_context", parameters={}, result={"error": type(exc).__name__})
            )
            return remember(query)
        emr_chunks = [
            c for c in chunks
            if str(c.get("source_type", "")).upper() == SourceType.EMR.value
            and (c.get("text") or c.get("content"))
        ]
        if not emr_chunks:
            return remember(query)
        # De-identified before the cut: a name can outlive the label that marks it as one.
        synopsis = _chart_synopsis(
            [{"text": patient_text.chart_row_for_model(str(c.get("text") or c.get("content")))} for c in emr_chunks]
        )
        if not synopsis:
            return remember(query)
        trace.messages.append(
            AgentMessage(
                role="system",
                agent_id="retrieval",
                model_endpoint="patient_context_lookup",
                content=f"Built retrieval-only patient synopsis from {len(emr_chunks)} EMR chunks.",
            )
        )
        return remember(f"{query}\n\nPatient retrieval context:\n{redact_phi_text(synopsis)}")

    async def _dispatch_agents(
        self,
        query: str,
        candidates: List,
        facets,
        patient_id: Optional[str],
        routed: Optional[str],
        missing: List[str],
        contradiction_review: bool,
        trace: AuditTrace,
    ):
        if not self.policy.enable_mac:
            trace.tool_calls.append(ToolCall(tool_name="pipeline.mac", parameters={}, result={"status": "skipped_by_pipeline"}))
            return []
        if not candidates:
            trace.tool_calls.append(
                ToolCall(
                    tool_name="pipeline.mac",
                    parameters={"passage_count": 0},
                    result={"status": "skipped_no_candidates"},
                )
            )
            return []
        batches = []
        always = {"quality"}
        targets = set(always)
        if isinstance(routed, list):
            targets.update(routed)
        elif routed:
            targets.add(routed)
        if "patient_applicability" in missing:
            targets.add("emr")
        if "guideline_concordance" in missing:
            targets.add("guideline")
        if "safety_contraindications" in missing:
            targets.add("safety")
        if "evidence_quality" in missing:
            targets.add("quality")
        if contradiction_review:
            targets.add("critic")
        if not routed and not missing:
            targets.update({"emr", "guideline", "safety", "quality", "critic"})

        async def _run(name: str, coro):
            batch = await coro
            batches.append(batch)
            trace.tool_calls.append(
                ToolCall(
                    tool_name=f"agent.{name}",
                    parameters={"query": query, "passage_count": len(candidates)},
                    result={"claims": len(batch.claims), "degraded": batch.degraded, "error": batch.error},
                )
            )
            if batch.degraded:
                trace.degraded_mode[f"agent_{name}"] = True
            trace.messages.append(
                AgentMessage(
                    role="assistant",
                    agent_id=name,
                    content=f"{name} emitted {len(batch.claims)} claims",
                )
            )

        if "emr" in targets and self.emr_agent:
            await _run("emr", self.emr_agent.explore(query, candidates, facets, patient_id))
        if "guideline" in targets and self.guideline_agent:
            await _run("guideline", self.guideline_agent.explore(query, candidates, facets))
        if "safety" in targets and self.safety_agent:
            await _run("safety", self.safety_agent.explore(query, candidates, facets))
        if "quality" in targets and self.quality_agent:
            await _run("quality", self.quality_agent.explore(query, candidates, facets))
        if "critic" in targets and self.critic_agent:
            await _run("critic", self.critic_agent.explore(query, candidates, facets))
        return batches

    async def _retrieve_with_sufficiency(
        self,
        query: str,
        query_spec: QuerySpec,
        org_id: str,
        patient_id: Optional[str],
        constraints: Dict[str, Any],
        trace: AuditTrace,
        ranked_out: Optional[List[RankedEvidenceItem]] = None,
    ):
        retrieval_query = await self._patient_query(query, org_id, patient_id, constraints, trace)
        trace.retrieval_query = redact_phi_text(retrieval_query)
        embeddings = await self.embedding_client.embed([LexicalRetriever.focus_query(retrieval_query)])
        query_embedding = embeddings[0] if embeddings else None
        if query_embedding is None:
            empty = EvidenceBundle(passages=[], total_tokens=0, cpg_count=0, emr_count=0, lit_count=0)
            return empty, None

        # A chart patient's question is also ranked in the words of the fact that decides it.
        rewritten = None
        if self.policy.enable_reranker and _patient_chart(retrieval_query) and question_in_scope(query):
            rewritten = await search_question(self.supervisor, query, _patient_chart(retrieval_query))
            trace.tool_calls.append(
                ToolCall(
                    tool_name="retrieval.search_question",
                    parameters={},
                    result={"search_question": redact_phi_text(rewritten) if rewritten else None},
                )
            )

        source_type_filter = SourceType.CPG if constraints.get("guideline_only") else None
        facets = query_spec.facets or QueryNormalizer.build_facets(query, query_spec, constraints, patient_id)
        if not query_spec.facets:
            query_spec.facets = facets
        iteration = 0
        all_candidates = []
        hints = None
        selected = []
        selected_ledger = []
        agent_weights = self.weights.weights()
        final_check = None
        last_embedded = retrieval_query

        while iteration < settings.MAX_RETRIEVE_LOOPS:
            loop_query = expand_query(retrieval_query, hints)
            if loop_query != last_embedded:
                expanded_embeddings = await self.embedding_client.embed(
                    [LexicalRetriever.focus_query(loop_query)]
                )
                if expanded_embeddings:
                    query_embedding = expanded_embeddings[0]
                    last_embedded = loop_query
            loop_filter = _source_filter_for_hints(source_type_filter, hints)
            candidates, retrieval_trace = await self.retriever.retrieve(
                query=loop_query,
                query_embedding=query_embedding,
                org_id=org_id,
                source_type_filter=loop_filter,
                patient_id=patient_id,
                hints=hints,
                constraints=constraints,
            )
            retrieval_trace.iteration = iteration
            retrieval_trace.query = redact_phi_text(loop_query)
            trace.retrieval_traces.append(retrieval_trace)
            trace.retrieval_backend = _name_retrieval_backend(retrieval_trace)
            if retrieval_trace.error:
                check = self.gate.check(
                    [],
                    facets,
                    [],
                    iteration=iteration,
                    constraints=constraints,
                    query_spec=query_spec,
                    stop_retrieval=True,
                )
                if check.policy_decision:
                    check.policy_decision.reason = "Retrieval failed."
                    check.policy_decision.action = PolicyAction.INSUFFICIENT_EVIDENCE
                    check.policy_decision.passed = False
                    check.policy_decision.retrieval_hints = {}
                check.passed = False
                check.action_taken = PolicyAction.INSUFFICIENT_EVIDENCE.value
                final_check = check
                trace.sufficiency_checks.append(check)
                if check.policy_decision:
                    trace.policy_decisions.append(check.policy_decision)
                trace.tool_calls.append(
                    ToolCall(
                        tool_name="retrieval.hybrid",
                        parameters={"iteration": iteration, "hints": hints or {}},
                        result={"union_count": 0, "error": retrieval_trace.error},
                    )
                )
                break
            trace.tool_calls.append(
                ToolCall(
                    tool_name="retrieval.hybrid",
                    parameters={"iteration": iteration, "hints": hints or {}},
                    result={"union_count": retrieval_trace.union_count},
                )
            )

            searched = LexicalRetriever.focus_query(topic_query(loop_query))
            # The chart's caution lines ride on that query so allergy and safety text ranks. They also
            # sink a passage that answers the question and says nothing about them, so with a chart the
            # question is scored alone as well.
            also: Dict[str, List[str]] = {}
            if _patient_chart(retrieval_query):
                alone = LexicalRetriever.focus_query(topic_query(expand_query(query, hints)))
                wordings = [alone] if alone != searched else []
                if rewritten:
                    wordings.append(rewritten)
                if wordings:
                    also["also"] = wordings
            candidates, rerank_trace = await self.retriever.rerank(searched, candidates, **also)
            rerank_trace.iteration = iteration
            trace.rerank_traces.append(rerank_trace)
            trace.tool_calls.append(
                ToolCall(
                    tool_name="retrieval.rerank",
                    parameters={"iteration": iteration},
                    result={"calibration_version": rerank_trace.calibration_version, "n": len(candidates)},
                )
            )

            by_id = {c.chunk_id: c for c in all_candidates}
            prev_ids = set(by_id.keys())
            for c in candidates:
                if c.chunk_id not in by_id:
                    by_id[c.chunk_id] = c
                else:
                    merge_candidate_scores(by_id[c.chunk_id], c)
            all_candidates = list(by_id.values())
            new_ids = set(by_id.keys()) - prev_ids

            if iteration > 0 and not new_ids:
                trace.tool_calls.append(
                    ToolCall(
                        tool_name="pipeline.mac",
                        parameters={"iteration": iteration, "skipped": "no_new_candidates"},
                        result={"count": 0},
                    )
                )
                preview = self.gate.check(
                    selected_ledger,
                    facets,
                    selected,
                    iteration=iteration,
                    constraints=constraints,
                    query_spec=query_spec,
                    contradictions=contradictions if "contradictions" in locals() else [],
                    query=query,
                )
                next_hints = (
                    preview.policy_decision.retrieval_hints if preview.policy_decision else {}
                )
                if retrieve_stall_action(
                    iteration=iteration,
                    max_loops=settings.MAX_RETRIEVE_LOOPS,
                    hints=hints,
                    next_hints=next_hints,
                    wants_more=self.policy.enable_retrieve_more and self.gate.should_retrieve_more(preview),
                ) == "continue":
                    final_check = preview
                    trace.sufficiency_checks.append(preview)
                    if preview.policy_decision:
                        trace.policy_decisions.append(preview.policy_decision)
                    hints = next_hints
                    iteration += 1
                    continue
                check = self.gate.check(
                    selected_ledger,
                    facets,
                    selected,
                    iteration=iteration,
                    constraints=constraints,
                    query_spec=query_spec,
                    contradictions=contradictions if "contradictions" in locals() else [],
                    stop_retrieval=True,
                    query=query,
                )
                final_check = check
                trace.sufficiency_checks.append(check)
                if check.policy_decision:
                    trace.policy_decisions.append(check.policy_decision)
                break

            progress.status("checking_evidence")
            routed = (hints or {}).get("routed_agents") or (hints or {}).get("routed_agent")
            missing = (hints or {}).get("missing_facets") or []
            ranked_candidates = self.retriever.rank(all_candidates, facets=facets)
            batches = await self._dispatch_agents(
                query=_model_question(query, retrieval_query),
                candidates=_specialist_candidates(ranked_candidates),
                facets=facets,
                patient_id=patient_id,
                routed=routed,
                missing=missing,
                contradiction_review=bool((hints or {}).get("contradiction_review")),
                trace=trace,
            )
            ledger = build_retrieval_ledger(ranked_candidates, facets)
            if self.policy.enable_mac:
                checked = None
                if settings.CLAIM_VERIFIER_ENABLED and any(b.claims for b in batches):
                    checked = await asyncio.to_thread(
                        agent_claim_support, batches, ranked_candidates, get_verifier().support
                    )
                    trace.tool_calls.append(
                        ToolCall(
                            tool_name="safety.agent_claim_check",
                            parameters={"claims": sum(len(b.claims) for b in batches)},
                            result={"checked": None if checked is None else len(checked)},
                        )
                    )
                ledger = merge_agent_claims(ledger, batches, ranked_candidates, checked)
                apply_claim_alignment(ranked_candidates, batches, facets)
            budget = self.policy.generation_token_budget
            selected = self.retriever.select(
                ranked_candidates,
                facets=facets,
                agent_weights=agent_weights,
                token_budget=budget,
            )
            selected = pack_bundle(selected, facets=facets, token_budget=budget)
            selected_ids = {p.chunk_id for p in selected}
            selected_ledger = filter_ledger(ledger, selected_ids)
            audited_ledger = filter_ledger(ledger, audit_chunk_ids(selected, ranked_candidates))
            detected_contradictions = detect_contradictions(audited_ledger)
            contradictions = (
                adjudicate_contradictions(detected_contradictions, batches)
                if self.policy.enable_mac
                else detected_contradictions
            )
            contradictions = list(contradictions) + chart_contradictions(
                _patient_chart(retrieval_query),
                audited_ledger,
            )
            contradictions = caution_current_medicine(_patient_chart(retrieval_query), audited_ledger, contradictions)
            check = self.gate.check(
                selected_ledger,
                facets,
                selected,
                iteration=iteration,
                constraints=constraints,
                query_spec=query_spec,
                contradictions=contradictions,
                query=query,
            )
            final_check = check
            trace.sufficiency_checks.append(check)
            if check.policy_decision:
                trace.policy_decisions.append(check.policy_decision)

            if check.passed:
                break
            if not self.policy.enable_retrieve_more or not self.gate.should_retrieve_more(check):
                break
            hints = check.policy_decision.retrieval_hints if check.policy_decision else {"increase_k": True}
            iteration += 1

        decision = None
        coverage = []
        contradictions = []
        if final_check and final_check.policy_decision:
            decision = final_check.policy_decision
            coverage = decision.facet_coverage
            contradictions = decision.contradictions
        if contradictions:
            pool = ranked_candidates if "ranked_candidates" in locals() else all_candidates
            selected.extend(cited_caution_passages(selected, pool, contradictions))
            if "ledger" in locals():
                selected_ledger = filter_ledger(ledger, {passage.chunk_id for passage in selected})

        # ``ranked_candidates`` is the final post-rerank/fusion state, before
        # MMR/token packing. It is the evaluator's observation point.
        ranked = self._document_rank(
            ranked_candidates if "ranked_candidates" in locals() else all_candidates,
            depth=self.policy.ranking_depth,
        )
        if ranked_out is not None:
            ranked_out[:] = ranked
        if selected:
            selected = prioritize_passages(list(selected))
            for trace_row in trace.rerank_traces[-1:]:
                trace_row.selected_chunk_ids = [p.chunk_id for p in selected]
                trace_row.rejected_chunk_ids = rejected_chunk_ids(
                    all_candidates,
                    {p.chunk_id for p in selected},
                )

        bundle = self.retriever.build_bundle(
            [passage for passage in selected if has_identity(passage)],
            facet_coverage=coverage,
            evidence_ledger=selected_ledger,
            contradictions=contradictions,
            policy_decision=decision,
        )
        return bundle, final_check

    @staticmethod
    def _document_rank(candidates: List, depth: int = 20) -> List[RankedEvidenceItem]:
        """Collapse final pre-pack chunk scores into a stable document ranking."""
        by_doc = {}
        for candidate in candidates:
            doc_id = str(candidate.doc_id or candidate.chunk_id)
            score = float(candidate.fusion_score if candidate.fusion_score is not None else (
                candidate.calibrated_score if candidate.calibrated_score is not None else (
                    candidate.rerank_score if candidate.rerank_score is not None else (candidate.dense_score or 0.0)
                )
            ))
            current = by_doc.get(doc_id)
            if current is None or score > current[0] or (score == current[0] and candidate.chunk_id < current[1].chunk_id):
                by_doc[doc_id] = (score, candidate)
        ordered = sorted(by_doc.items(), key=lambda item: (-item[1][0], item[0]))[:depth]
        return [
            RankedEvidenceItem(
                doc_id=doc_id,
                winning_chunk_id=candidate.chunk_id,
                rank=index,
                score=score,
                dense_score=candidate.dense_score,
                lexical_score=candidate.lexical_score,
                rerank_score=candidate.rerank_score,
                fusion_score=candidate.fusion_score,
                source_type=candidate.source_type,
            )
            for index, (doc_id, (score, candidate)) in enumerate(ordered, start=1)
        ]

    def _render_final_answer(self, answer_data: Dict[str, Any], evidence_bundle: EvidenceBundle) -> str:
        """Backward-compatible grounded renderer used by safety/unit callers.

        Citation filtering lives in ``SynthesisAgent._render``. Delegating here
        keeps one implementation: fabricated chunk IDs are rejected against the
        accepted EvidenceBundle rather than reimplementing grounding logic in
        the orchestrator.
        """
        answer, _provenance = self.synthesis_agent._render(answer_data, evidence_bundle)
        return answer

    def _citations(self, evidence_bundle: EvidenceBundle) -> List[Dict[str, Any]]:
        facets_by_chunk = {entry.chunk_id: entry.facets for entry in evidence_bundle.evidence_ledger}
        return [build_citation(passage, facets_by_chunk.get(passage.chunk_id, [])) for passage in evidence_bundle.passages]

    async def close(self) -> None:
        """Close each owned HTTP client exactly once."""
        clients = [
            self.supervisor,
            self.emr_llm,
            self.guideline_llm,
            self.safety_llm,
            self.quality_llm,
            self.critic_llm,
            self.embedding_client,
            self.reranker_client,
        ]
        seen = set()
        for client in clients:
            if client is None or id(client) in seen:
                continue
            seen.add(id(client))
            close = getattr(client, "close", None)
            if close is not None:
                await close()
