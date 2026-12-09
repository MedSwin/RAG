"""Clinician differential: most likely, expanded and can't-miss tiers.

Methods inherited from the systems studied in reports/Elite CDSS methods for MedSwin.md:

* Glass Health's three tiers (most likely, expanded, can't miss) and DXplain's harm-if-missed
  ordering: a deterministic must-not-miss checklist (app/safety/redflags.py) fires on the wording
  of the presentation, independent of the model and of retrieval.
* MedCite-style post-hoc citation: every diagnosis cites passages the model was actually shown;
  invented ids are dropped, and a "most likely" diagnosis with no valid citation is demoted.
* The same evidence gate and abstention as the chat pipelines. With thin evidence the response is
  the checklist plus a plain statement that the evidence is insufficient. No ranked list is invented.
* The rule-based number and drug check, and MiniCheck when enabled, run over each rationale.

The output is clinician decision support. It never states a final diagnosis.
"""

from __future__ import annotations

import logging
import re
import time
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

from pydantic import BaseModel, Field

from app.agents.base import prioritize_passages
from app.core.config import settings
from app.medswin.topical import key_terms, term_weight, topical_facet
from app.safety.grounding import GroundingChecker, split_sentences
from app.safety.redflags import REVIEWED, check_red_flags, merge_alerts
from app.safety.verifier import get_verifier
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
_MAX_PASSAGES = 8
_PASSAGE_CHARS = 900
_LOCAL_PASSAGES = 3
_LOCAL_PASSAGE_CHARS = 700
_ADVISORY_RATIONALE = re.compile(r"no retrieved evidence", re.I)


class DifferentialItem(BaseModel):
    diagnosis: str
    rationale: str = ""
    evidence_ids: List[str] = Field(default_factory=list)
    supported: bool = False
    verified: Optional[bool] = None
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


def presentation_facet(presentation: str):
    """The topical facet over the presentation's most specific terms.

    A case write-up has far more terms than a one-line question, so requiring all of them to
    appear in the evidence would withhold every case. The six most specific terms stand in.
    """
    facet = topical_facet(presentation, settings.SUFF_TOPICAL_THRESHOLD)
    ranked = sorted(facet.keywords, key=lambda t: (-term_weight(t), -len(t)))[:6]
    return facet.model_copy(update={"keywords": ranked})


def build_items(
    raw: Dict[str, Any],
    passages_by_id: Dict[str, str],
    context_texts: Sequence[str],
    verify: Optional[Any] = None,
    min_support: float = 0.5,
) -> Dict[str, List[DifferentialItem]]:
    """Turn the model's JSON into checked items. Pure, so it can be tested without a model."""
    checker = GroundingChecker(list(passages_by_id.values()), context_texts)
    tiers: Dict[str, List[DifferentialItem]] = {"most_likely": [], "expanded": [], "cant_miss": []}
    for tier in tiers:
        entries = raw.get(tier) or []
        if not isinstance(entries, list):
            continue
        for entry in entries:
            if not isinstance(entry, dict) or not str(entry.get("diagnosis") or "").strip():
                continue
            ids = [i for i in dict.fromkeys(_strings(entry.get("evidence_ids"))) if i in passages_by_id]
            kept, removed = [], 0
            for sentence in split_sentences(str(entry.get("rationale") or "")):
                numbers, drugs = checker.unsupported(sentence)
                if numbers or drugs:
                    removed += 1
                    continue
                kept.append(sentence)
            rationale = " ".join(kept)
            item = DifferentialItem(
                diagnosis=str(entry["diagnosis"]).strip(),
                rationale=rationale,
                evidence_ids=ids,
                supported=bool(ids),
                findings_for=_strings(entry.get("findings_for"))[:6],
                findings_against=_strings(entry.get("findings_against"))[:6],
                discriminating_test=str(entry.get("discriminating_test") or "").strip(),
                removed_sentences=removed,
            )
            if verify and ids and rationale and not _ADVISORY_RATIONALE.search(rationale):
                scores = verify([passages_by_id[i] for i in ids], [rationale])
                if scores is not None:
                    item.verified = scores[0] >= min_support
                    if not item.verified:
                        # The cited passages do not carry this reasoning. Keep the diagnosis,
                        # drop the unsupported justification and the claim of support.
                        item.rationale, item.supported = "", False
            tiers[tier].append(item)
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
        try:
            spec = await self.o.normalizer.normalize(presentation, trace)
            spec.facets = [presentation_facet(presentation)]
            bundle, _check = await self.o._retrieve_with_sufficiency(
                query=presentation,
                query_spec=spec,
                org_id=org_id,
                patient_id=patient_id,
                constraints={"source_policy": "ANY"},
                trace=trace,
            )
            decision = bundle.policy_decision
            if decision is None or not decision.passed:
                response.abstained = True
                response.reason = INSUFFICIENT
                response.generator_profile = None
            else:
                tiers, raw_extra = await self._generate(presentation, bundle, response, degraded)
                response.next_best_tests = raw_extra.get("next_best_tests", [])
                response.missing_information = raw_extra.get("missing_information", [])
                if not any(tiers.values()):
                    response.abstained = True
                    response.reason = "The model did not return a usable differential."
        except Exception as exc:  # noqa: BLE001 - the checklist must still reach the clinician
            logger.error("Differential failed: %s", exc, exc_info=True)
            degraded["differential"] = True
            response.abstained = True
            response.reason = "The differential could not be generated."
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

    async def _generate(self, presentation, bundle, response, degraded):
        local = getattr(self.o.supervisor, "backend", "") in _LOCAL_BACKENDS
        limit, chars = (_LOCAL_PASSAGES, _LOCAL_PASSAGE_CHARS) if local else (_MAX_PASSAGES, _PASSAGE_CHARS)
        shown = prioritize_passages(list(bundle.passages))[:limit]
        by_id = {p.chunk_id: (p.text or "")[:chars] for p in shown}
        evidence = "\n\n".join(f"[{cid}] {text}" for cid, text in by_id.items())
        user = (
            f"Case:\n{presentation}\n\nEvidence:\n{evidence}\n\n"
            f"Valid chunk_ids: {', '.join(by_id)}\n\n"
            "Return the differential as JSON with most_likely, expanded, cant_miss, next_best_tests, missing_information."
        )
        reply = await self.o.supervisor.call_llm(
            [{"role": "system", "content": prompt.SYSTEM}, {"role": "user", "content": user}],
            json_schema=prompt.SCHEMA,
            temperature=0.2,
        )
        try:
            raw = extract_json_object(str(reply.get("content") or ""))
        except Exception:  # noqa: BLE001
            raw = {}
        if not isinstance(raw, dict):
            raw = {}
        verifier = get_verifier() if settings.CLAIM_VERIFIER_ENABLED else None
        tiers = build_items(
            raw,
            by_id,
            [presentation],
            verify=verifier.support if verifier else None,
            min_support=settings.CLAIM_VERIFIER_MIN_SUPPORT,
        )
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
