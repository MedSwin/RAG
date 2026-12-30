"""Clinician differential: most likely, expanded and can't-miss tiers.

Methods inherited from the systems studied in reports/Elite CDSS methods for MedSwin.md:

* Glass Health's three tiers (most likely, expanded, can't miss) and DXplain's harm-if-missed
  ordering: a deterministic must-not-miss checklist (app/safety/redflags.py) fires on the wording
  of the presentation, independent of the model and of retrieval.
* MedCite-style post-hoc citation: every diagnosis cites passages the model was actually shown;
  invented ids are dropped, and a "most likely" diagnosis with no valid citation is demoted.
* The same evidence gate and abstention as the chat pipelines. With thin evidence the response is
  the checklist plus a plain statement that the evidence is insufficient. No ranked list is invented.
* The rule-based number and drug check runs over each rationale; a citation must be about its diagnosis and a finding must appear in the case. MiniCheck is not used here: a literature passage cannot entail reasoning about one patient.

The output is clinician decision support. It never states a final diagnosis.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

from pydantic import BaseModel, Field

from app.agents.base import prioritize_passages
from app.core.config import settings
from app.retrieval.lexical import LexicalRetriever
from app.medswin.topical import key_terms, term_coverage, topical_coverage, topical_facet
from app.safety import patient_text
from app.safety.grounding import GroundingChecker, split_sentences
from app.safety.untrusted import quote_untrusted
from app.safety.redflags import REVIEWED, check_red_flags, merge_alerts
from app.safety.risk_numbers import RiskNumbers
from app.schemas.traces import AuditTrace, ToolCall
from app.services.medswin.governance import redact_phi_text
from app.services.prompts import differential as prompt
from app.services.prompts.structured import extract_json_object

logger = logging.getLogger(__name__)

DISCLAIMER = (
    "Clinician decision support only. This list prompts review and is not a diagnosis. "
    "Confirm every item against the patient and local guidance."
)
INSUFFICIENT = "The retrieved evidence is not sufficient to rank a differential for this presentation."
_LOCAL_BACKENDS = {"medswin_local", "local_http"}
_MAX_PASSAGES = 10
_PASSAGE_CHARS = 900
_LOCAL_PASSAGES = 3
_LOCAL_PASSAGE_CHARS = 700
_ADVISORY_RATIONALE = re.compile(r"no retrieved evidence", re.I)


class DifferentialItem(BaseModel):
    diagnosis: str
    rationale: str = ""
    evidence_ids: List[str] = Field(default_factory=list)
    supported: bool = False
    findings_for: List[str] = Field(default_factory=list)
    findings_against: List[str] = Field(default_factory=list)
    discriminating_test: str = ""
    source: str = "model"
    why: str = ""
    removed_sentences: int = 0


class DifferentialResponse(BaseModel):
    trace_id: str
    abstained: bool = False
    reason: str = ""
    most_likely: List[DifferentialItem] = Field(default_factory=list)
    expanded: List[DifferentialItem] = Field(default_factory=list)
    cant_miss: List[DifferentialItem] = Field(default_factory=list)
    next_best_tests: List[Dict[str, Any]] = Field(default_factory=list)
    missing_information: List[str] = Field(default_factory=list)
    red_flag_alerts: List[Dict[str, Any]] = Field(default_factory=list)
    red_flags_reviewed: bool = REVIEWED
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    disclaimer: str = DISCLAIMER
    degraded_mode: Dict[str, bool] = Field(default_factory=dict)
    timing_ms: Dict[str, float] = Field(default_factory=dict)
    generator_profile: Optional[str] = None
    gate: Dict[str, Any] = Field(default_factory=dict)


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", (name or "").lower()).strip()


def _same_diagnosis(a: str, b: str) -> bool:
    na, nb = _norm(a), _norm(b)
    if not na or not nb:
        return False
    if na in nb or nb in na:
        return True
    wa, wb = {w for w in na.split() if len(w) > 3}, {w for w in nb.split() if len(w) > 3}
    return bool(wa and wb and len(wa & wb) / min(len(wa), len(wb)) >= 0.6)


def _strings(value: Any) -> List[str]:
    if isinstance(value, str):
        return [value.strip()] if value.strip() else []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v or "").strip()]
    return []


def coverage_passages(passages: Sequence[Any]) -> List[Any]:
    """Score differential coverage from the reranker when it ran, otherwise from fusion or dense.

    Chat inclusion still uses the calibrated score only. A rerank miss must not hide a
    differential whose passages already name the findings.
    """
    scored = []
    for passage in passages:
        if getattr(passage, "calibrated_score", None) is None:
            fallback = getattr(passage, "fusion_score", None)
            if fallback is None:
                fallback = getattr(passage, "dense_score", None)
            if fallback is not None and hasattr(passage, "model_copy"):
                scored.append(passage.model_copy(update={"calibrated_score": float(fallback)}))
                continue
        scored.append(passage)
    return scored


def presentation_facet(presentation: str, findings: Optional[Sequence[str]] = None):
    """The topical facet for a case.

    Raw case notes are mostly narrative ('transferred', 'reportedly', 'yesterday'), so their words
    say nothing about whether the evidence is on topic. When the model has named the key findings
    those are used (at most four). Without them the facet has no terms and the decision rests on
    the reranker's score alone.
    """
    facet = topical_facet(presentation, settings.SUFF_TOPICAL_THRESHOLD)
    terms = [t.strip().lower() for t in (findings or []) if str(t or "").strip()][:4]
    return facet.model_copy(update={"keywords": terms})


_MIN_CITATION_RELEVANCE = 0.5
_MIN_FINDING_COVERAGE = 0.5


def _about(diagnosis: str, passage_text: str) -> bool:
    """True when the passage mentions what the diagnosis names (weighted, stem-matched)."""
    terms = key_terms(diagnosis)
    return bool(terms) and term_coverage(terms, [passage_text]) >= _MIN_CITATION_RELEVANCE


def _flatten(entries: Any) -> List[Any]:
    """Unwrap items a small model nests inside a copy of the schema ({"type": "array", "items": [...]})."""
    out: List[Any] = []
    for entry in entries if isinstance(entries, list) else []:
        if isinstance(entry, dict) and "diagnosis" not in entry and isinstance(entry.get("items"), list):
            out.extend(_flatten(entry["items"]))
        else:
            out.append(entry)
    return out


def build_items(
    raw: Dict[str, Any],
    passages_by_id: Dict[str, str],
    context_texts: Sequence[str],
) -> Dict[str, List[DifferentialItem]]:
    """Turn the model's JSON into checked items. Pure, so it can be tested without a model.

    Four deterministic checks, none of which asks a literature passage to entail patient-specific
    reasoning (it cannot):
    * a citation stays only if the passage is about the diagnosis it is cited for;
    * a finding stays only if its terms appear in the case text;
    * a rationale sentence is removed if it names a number or drug that neither the case nor the
      evidence contains;
    * so is one that gives a probability or risk no source supplies (risk_numbers.py).
    """
    case_text = " ".join(context_texts)
    from app.safety.risk_scores import computed_score_context

    checker = GroundingChecker(
        list(passages_by_id.values()),
        [*context_texts, *computed_score_context(case_text)],
    )
    risks = RiskNumbers(case_text, passages_by_id.values(), chart=[case_text])
    tiers: Dict[str, List[DifferentialItem]] = {"most_likely": [], "expanded": [], "cant_miss": []}
    for tier in tiers:
        entries = _flatten(raw.get(tier) or [])
        for entry in entries:
            if not isinstance(entry, dict) or not str(entry.get("diagnosis") or "").strip():
                continue
            diagnosis = str(entry["diagnosis"]).strip()
            cited = [i for i in dict.fromkeys(_strings(entry.get("evidence_ids"))) if i in passages_by_id]
            ids = [i for i in cited if _about(diagnosis, passages_by_id[i])]
            kept, removed = [], 0
            for sentence in split_sentences(str(entry.get("rationale") or "")):
                numbers, drugs = checker.unsupported(sentence)
                if numbers or drugs or risks.unsourced(sentence):
                    removed += 1
                    continue
                kept.append(sentence)

            def _in_case(phrases: Any) -> List[str]:
                out = []
                for phrase in _strings(phrases)[:6]:
                    terms = key_terms(phrase)
                    if terms and term_coverage(terms, [case_text]) >= _MIN_FINDING_COVERAGE:
                        out.append(phrase)
                    else:
                        nonlocal removed
                        removed += 1
                return out

            tiers[tier].append(
                DifferentialItem(
                    diagnosis=diagnosis,
                    rationale=" ".join(kept),
                    evidence_ids=ids,
                    supported=bool(ids),
                    findings_for=_in_case(entry.get("findings_for")),
                    findings_against=_in_case(entry.get("findings_against")),
                    discriminating_test=str(entry.get("discriminating_test") or "").strip(),
                    removed_sentences=removed,
                )
            )
    # A "most likely" diagnosis needs evidence. Without it, it is only a possibility.
    still: List[DifferentialItem] = []
    for item in tiers["most_likely"]:
        (still if item.supported else tiers["expanded"]).append(item)
    tiers["most_likely"] = still[:3]
    tiers["expanded"] = tiers["expanded"][:6]
    seen: List[str] = []
    for tier in ("most_likely", "expanded", "cant_miss"):
        unique = []
        for item in tiers[tier]:
            if any(_same_diagnosis(item.diagnosis, s) for s in seen):
                continue
            seen.append(item.diagnosis)
            unique.append(item)
        tiers[tier] = unique
    return tiers


def add_checklist(tiers: Dict[str, List[DifferentialItem]], alerts: Sequence[Dict[str, Any]]) -> None:
    """Add every must-not-miss diagnosis the model did not raise to the can't-miss tier."""
    present = [i.diagnosis for t in tiers.values() for i in t]
    for entry in merge_alerts(alerts):
        if any(_same_diagnosis(entry["diagnosis"], p) for p in present):
            # Already raised: record the checklist reason on the model's own item.
            for item in tiers["cant_miss"] + tiers["expanded"] + tiers["most_likely"]:
                if _same_diagnosis(entry["diagnosis"], item.diagnosis) and not item.why:
                    item.why = entry["why"]
            continue
        tiers["cant_miss"].append(
            DifferentialItem(diagnosis=entry["diagnosis"], why=entry["why"], source="checklist", supported=False)
        )
        present.append(entry["diagnosis"])


class DifferentialService:
    """Builds a differential using an existing orchestrator's retrieval, gate and LLM client."""

    def __init__(self, orchestrator: Any):
        self.o = orchestrator

    async def run(
        self,
        presentation: str,
        user_id: str,
        org_id: str,
        patient_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ) -> DifferentialResponse:
        started = time.perf_counter()
        trace_id = str(uuid.uuid4())
        degraded: Dict[str, bool] = {}
        presentation = redact_phi_text(presentation)
        alerts = check_red_flags(presentation)
        trace = AuditTrace(
            trace_id=trace_id,
            session_id=session_id or str(uuid.uuid4()),
            user_id=user_id,
            org_id=org_id,
            query=presentation,
            patient_id=patient_id,
            pipeline=self.o.pipeline,
        )
        response = DifferentialResponse(trace_id=trace_id, red_flag_alerts=alerts)
        tiers: Dict[str, List[DifferentialItem]] = {"most_likely": [], "expanded": [], "cant_miss": []}
        budget = float(settings.CHAT_DEADLINE_S or 0)
        try:
            async with asyncio.timeout(budget if budget > 0 else None):
                await patient_text.start(
                    getattr(self.o.supervisor, "backend", ""), patient_id, org_id, getattr(self.o, "chunk_repo", None)
                )
                presentation = patient_text.patient_text_for_model(presentation)
                t = time.perf_counter()
                representation, findings, candidates = await self._represent(presentation)
                response.timing_ms["represent"] = round((time.perf_counter() - t) * 1000.0, 1)
                # Evidence is fetched for each hypothesis, the way i-MedRAG and MAI-DxO iterate, and for
                # the leading findings, so each candidate is ranked against passages about it.
                queries = list(dict.fromkeys(candidates[:5] + findings[:2])) or [representation]
                t = time.perf_counter()
                passages = await self._gather(queries, presentation, org_id, patient_id, trace, findings)
                response.timing_ms["retrieve"] = round((time.perf_counter() - t) * 1000.0, 1)
                strength_basis = coverage_passages(
                    sorted(passages, key=lambda p: -(p.calibrated_score or p.fusion_score or p.dense_score or 0.0))
                )
                # The differential lists hypotheses, each tied to a cited passage. It does not recommend
                # treatment, so unresolved "caution" conflicts between literature passages (the clinical
                # gate's veto) do not apply. What matters is whether the evidence is on topic.
                # Named findings decide the topic when the model supplied them. Without findings the
                # facet has no terms and the decision rests on the reranker's score.
                strength = topical_coverage(
                    presentation_facet(presentation, findings),
                    strength_basis,
                    settings.SUFF_T_INCLUSION,
                )
                response.gate = {
                    "topical_probability": round(strength.coverage_probability, 3),
                    "threshold": strength.threshold,
                    "search_queries": queries,
                    "representation": representation,
                    "top_scores": [round(p.calibrated_score or 0.0, 3) for p in strength_basis[:5]],
                }
                if strength.status != "satisfied":
                    response.abstained = True
                    response.reason = INSUFFICIENT
                    response.generator_profile = None
                else:
                    t = time.perf_counter()
                    tiers, raw_extra = await self._generate(presentation, passages, response, degraded)
                    response.timing_ms["generate"] = round((time.perf_counter() - t) * 1000.0, 1)
                    response.next_best_tests = raw_extra.get("next_best_tests", [])
                    response.missing_information = raw_extra.get("missing_information", [])
                    if not any(tiers.values()):
                        response.abstained = True
                        response.reason = "The model did not return a usable differential."
        except Exception as exc:  # noqa: BLE001 - the checklist must still reach the clinician
            timed_out = isinstance(exc, TimeoutError) and budget > 0
            if timed_out:
                logger.warning("Differential %s passed its %.0f s budget; ending it in an abstention", trace_id, budget)
                degraded["deadline"] = True
                response.reason = "The differential did not finish within the time allowed."
            else:
                logger.error("Differential failed: %s", exc, exc_info=True)
                response.reason = "The differential could not be generated."
            degraded["differential"] = True
            response.abstained = True
        add_checklist(tiers, alerts)
        response.most_likely, response.expanded, response.cant_miss = tiers["most_likely"], tiers["expanded"], tiers["cant_miss"]
        response.degraded_mode = degraded
        response.timing_ms["total"] = round((time.perf_counter() - started) * 1000.0, 2)
        trace.completed_at = datetime.utcnow()
        trace.degraded_mode = degraded
        trace.tool_calls.append(
            ToolCall(
                tool_name="differential",
                parameters={"red_flag_rules": [a["rule_id"] for a in alerts]},
                result={"abstained": response.abstained, "tiers": {k: len(v) for k, v in tiers.items()}},
            )
        )
        await self.o._persist_trace(trace, org_id, degraded)
        return response

    async def _call(self, messages, schema, temperature, max_tokens: int):
        """One model call, retried: a router sometimes returns an empty completion, and a reasoning
        model can spend a small token budget before it writes anything."""
        last: Optional[Exception] = None
        for _ in range(3):
            try:
                return await self.o.supervisor.call_llm(
                    messages, json_schema=schema, temperature=temperature, max_tokens=max_tokens
                )
            except Exception as exc:  # noqa: BLE001
                last = exc
        raise last  # type: ignore[misc]

    async def _gather(self, queries, presentation, org_id, patient_id, trace, findings):
        """Retrieve per query and merge by best score.

        Each query is a single key finding. A reranker scores one finding against the literature
        far higher than a sentence mixing age, history and findings, and a differential needs
        evidence for each candidate cause, not for the case as a whole. The query specification is
        built directly so no model call is needed for it.
        """
        per_query: List[List[Any]] = []
        constraints = {"source_policy": "ANY"}
        for query in queries:
            # One retrieve-and-rerank pass per query. The clinical sufficiency loop re-retrieves
            # until its facets are met, which cost 15 seconds a query and a differential does
            # not need: it judges each candidate on the passages found for it.
            focus = LexicalRetriever.focus_query(query)
            embeddings = await self.o.embedding_client.embed([focus])
            if not embeddings:
                per_query.append([])
                continue
            candidates, _trace = await self.o.retriever.retrieve(
                query=query,
                query_embedding=embeddings[0],
                org_id=org_id,
                source_type_filter=None,
                patient_id=patient_id,
                hints=None,
                constraints=constraints,
            )
            candidates, _rerank = await self.o.retriever.rerank(focus, candidates)
            best_per_doc: Dict[str, Any] = {}
            for passage in candidates:
                held = best_per_doc.get(passage.doc_id)
                if held is None or (passage.calibrated_score or 0.0) > (held.calibrated_score or 0.0):
                    best_per_doc[passage.doc_id] = passage
            ranked = sorted(best_per_doc.values(), key=lambda p: -(p.calibrated_score or 0.0))
            scored = any(p.calibrated_score is not None for p in ranked)
            # No scores means the reranker failed open: keep the retrieval order rather than nothing.
            kept = [p for p in ranked if not scored or (p.calibrated_score or 0.0) >= settings.DIFFERENTIAL_MIN_PASSAGE_SCORE][:4]
            per_query.append(kept)
            trace.tool_calls.append(
                ToolCall(
                    tool_name="differential.retrieve",
                    parameters={"query": redact_phi_text(query)[:200]},
                    result={
                        "kept": [[p.chunk_id, round(p.calibrated_score or 0.0, 3)] for p in kept],
                        "below_floor": sum(1 for p in ranked[:4] if p not in kept),
                    },
                )
            )
        # Round robin, so every query contributes before any one of them fills the prompt; within a
        # round the stronger passage goes first, since the 7B leans on the first passage it reads.
        ordered: List[Any] = []
        seen: set = set()
        for rank in range(max((len(q) for q in per_query), default=0)):
            round_items = [passages[rank] for passages in per_query if rank < len(passages)]
            for passage in sorted(round_items, key=lambda p: -(p.calibrated_score or 0.0)):
                if passage.chunk_id not in seen:
                    seen.add(passage.chunk_id)
                    ordered.append(passage)
        return ordered

    async def _represent(self, presentation: str) -> tuple[str, List[str], List[str]]:
        """A one-sentence problem representation and its key findings, used to search.

        A reranker scores a whole case note poorly against literature passages; a short problem
        representation is how MAI-DxO, Glass and clinicians themselves frame a search. If the model
        call fails the first 400 characters of the case stand in, with no key findings.
        """
        try:
            reply = await self._call(
                [{"role": "system", "content": prompt.PROBLEM_SYSTEM}, {"role": "user", "content": presentation[:3000]}],
                prompt.PROBLEM_SCHEMA,
                0.0,
                2048,
            )
            data = extract_json_object(str(reply.get("content") or ""))
            rep = str((data or {}).get("representation") or "").strip()
            findings = _strings((data or {}).get("key_findings"))
            candidates = _strings((data or {}).get("candidate_diagnoses"))
            if rep:
                return rep, findings, candidates
        except Exception as exc:  # noqa: BLE001
            logger.warning("Problem representation failed: %s", exc)
        return presentation[:400], [], []

    async def _generate(self, presentation, passages, response, degraded):
        local = getattr(self.o.supervisor, "backend", "") in _LOCAL_BACKENDS
        limit, chars = (_LOCAL_PASSAGES, _LOCAL_PASSAGE_CHARS) if local else (_MAX_PASSAGES, _PASSAGE_CHARS)
        shown = list(passages)[:limit]
        if local:
            # Measured on TREC-CDS: the 7B's compact differential has weak citations and findings.
            degraded["local_model_low_reliability"] = True
        by_id = {p.chunk_id: quote_untrusted(patient_text.passage_for_model(p)[:chars]) for p in shown}
        evidence = "\n\n".join(f"[{cid}] {text}" for cid, text in by_id.items())
        user = (
            f"Case:\n{presentation}\n\nEvidence:\n{evidence}\n\n"
            f"Valid chunk_ids: {', '.join(by_id)}\n\n"
            + (
                "Return the differential as JSON with most_likely, expanded, cant_miss."
                if local
                else "Return the differential as JSON with most_likely, expanded, cant_miss, next_best_tests, missing_information."
            )
        )
        reply = await self._call(
            [{"role": "system", "content": prompt.SYSTEM_COMPACT if local else prompt.SYSTEM}, {"role": "user", "content": user}],
            None if local else prompt.SCHEMA,
            0.2,
            600 if local else 6000,
        )
        try:
            raw = extract_json_object(str(reply.get("content") or ""))
        except Exception:  # noqa: BLE001
            raw = {}
        if not isinstance(raw, dict):
            raw = {}
        tiers = build_items(raw, by_id, [presentation])
        if not any(tiers.values()):
            # The reply can restate the case, so only its length is logged by default.
            logger.warning("Differential reply held no usable items (%d chars)", len(str(reply.get("content") or "")))
        used = {i for t in tiers.values() for it in t for i in it.evidence_ids}
        response.citations = [
            {"chunk_id": p.chunk_id, "doc_id": p.doc_id, "source_type": getattr(p.source_type, "value", str(p.source_type)), "snippet": (p.text or "")[:240]}
            for p in shown
            if p.chunk_id in used
        ]
        extra = {
            "next_best_tests": [t for t in (raw.get("next_best_tests") or []) if isinstance(t, dict) and str(t.get("test") or "").strip()][:3],
            "missing_information": _strings(raw.get("missing_information"))[:6],
        }
        response.generator_profile = getattr(self.o.supervisor, "model", None) or None
        return tiers, extra
