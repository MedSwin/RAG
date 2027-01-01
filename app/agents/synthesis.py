"""Final synthesis agent — only after sufficiency gate accepts."""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, Dict, List, Optional, Sequence

import app.agents.decision as yes_no_decision
from app.agents.answer_stream import flag_first
from app.agents.premise import check_premise, guidance_line, is_yes_no_question
from app.agents.base import (
    _caution_head,
    _is_prompt_caution,
    _make_room_for_new_drug,
    prioritize_passages,
)
from app.core import progress
from app.core.config import settings
from app.schemas.enums import SourceType
from app.schemas.evidence import AnswerArtifact, AnswerProvenance, CandidatePassage, EvidenceBundle
from app.schemas.facets import FacetCoverage
from app.services.adapters.llm import LLMClient
from app.safety.patient_text import passage_for_model
from app.services.medswin.governance import ensure_cds_language, lead_with_caution
from app.services.prompts import answer as answer_prompt
from app.services.prompts import decision as decision_prompt
from app.services.prompts.benchmark import normalise_exact_answer
from app.services.prompts.structured import extract_json_object
from app.safety.grounding import drop_questions, ground_answer, verify_answer
from app.safety.risk_numbers import RiskNumbers
from app.safety.risk_scores import attach_computed_score, chart_texts_for_scores, computed_score_context
from app.safety.verifier import get_verifier
from app.safety.untrusted import quote_untrusted

logger = logging.getLogger(__name__)

UNGROUNDED_ANSWER = (
    "No sentence of the model's answer was supported by the accepted evidence, so it was withheld."
)
# Story S-verdict-3: the written answer contradicted the independent evidence check twice.
CONTRADICTED_ANSWER = (
    "The written answer contradicted the independent check of the evidence and could not be "
    "repaired, so it was withheld. Review the passages directly."
)


_LOCAL_BACKENDS = {"medswin_local", "local_http"}
_INLINE_CITATION_USE = "inline cited supporting evidence"
_MATCHED_CITATION_USE = "supports the answer (matched by the claim check; the model cited no passage)"
_CHUNK_TOKEN = re.compile(r"[A-Za-z0-9_.:\-]+")


def _text_items(value: Any) -> List[str]:
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item or "").strip()]
    return []


def _bounded_local_evidence(passages: Sequence[CandidatePassage]) -> tuple[str, List[str]]:
    """Keep a 2,048-token synthesis prompt inside about 2,800 evidence characters."""
    ordered = prioritize_passages(list(passages))
    cautions = [passage for passage in ordered if _is_prompt_caution(passage)]
    others = [passage for passage in ordered if passage not in cautions]
    parts: List[tuple] = []

    def _render(items: List[tuple]) -> str:
        return "\n\n".join(f"[{chunk_id}] {body}" for chunk_id, body, _caution in items)

    for passage in cautions + others:
        caution = _is_prompt_caution(passage)
        if caution:
            parts = _make_room_for_new_drug(
                parts, lambda item: item[1], passage.text or "", len(parts) >= 12
            )
        if len(parts) >= 12:
            break
        if len(parts) >= 6 and not caution:
            break
        body = quote_untrusted(lead_with_caution(passage_for_model(passage)))[:450]
        candidate = (passage.chunk_id, body, caution)
        if len(_render(parts + [candidate])) <= 2800:
            parts.append(candidate)
            continue
        if caution:
            head = _caution_head(body)
            shrunk = []
            for chunk_id, old_body, old_caution in parts:
                if not old_caution:
                    shrunk.append((chunk_id, old_body, False))
                    continue
                short = _caution_head(old_body)
                shrunk.append((chunk_id, short if len(short) < len(old_body) else old_body, True))
            fitted = None
            for new_body in (body, head):
                trial = shrunk + [(passage.chunk_id, new_body, True)]
                if len(_render(trial)) <= 2800:
                    fitted = trial
                    break
            if fitted is not None:
                parts = fitted
            continue
        used = len(_render(parts))
        separator = 2 if parts else 0
        room = 2800 - used - separator - len(f"[{passage.chunk_id}] ")
        if room <= 0:
            break
        block_body = quote_untrusted(lead_with_caution(passage_for_model(passage)))[:room]
        trial = parts + [(passage.chunk_id, block_body, caution)]
        if len(_render(trial)) > 2800:
            break
        parts.append((passage.chunk_id, block_body, caution))
    return _render(parts), [chunk_id for chunk_id, _body, _caution in parts]


def _valid_chunk_id_line(
    passages: Sequence[CandidatePassage],
    limit: int = 500,
    ordered_ids: Optional[Sequence[str]] = None,
) -> str:
    shown: List[str] = []
    text = ""
    seen = set()
    if ordered_ids is None:
        ordered = prioritize_passages(list(passages))
    else:
        lookup = {passage.chunk_id: passage for passage in passages}
        ordered = [lookup[chunk_id] for chunk_id in ordered_ids if chunk_id in lookup]
    for passage in ordered:
        chunk_id = passage.chunk_id
        if chunk_id in seen:
            continue
        seen.add(chunk_id)
        addition = (", " if shown else "") + chunk_id
        if ordered_ids is None and shown and len(text) + len(addition) > limit:
            break
        shown.append(chunk_id)
        text += addition
    return text


def _inline_chunk_ids(answer: str, allowed: set[str]) -> List[str]:
    """Read bracketed chunk ids in appearance order. Ignore bare tokens."""
    if not answer or not allowed:
        return []
    hits: List[tuple[int, str]] = []
    for match in re.finditer(r"\[([^\[\]]+)\]", answer):
        inner = match.group(1).strip()
        if inner in allowed:
            hits.append((match.start(), inner))
            continue
        for token in _CHUNK_TOKEN.findall(inner):
            if token in allowed:
                hits.append((match.start(), token))
    hits.sort(key=lambda item: (item[0], item[1]))
    ordered: List[str] = []
    seen = set()
    for _, chunk_id in hits:
        if chunk_id in allowed and chunk_id not in seen:
            seen.add(chunk_id)
            ordered.append(chunk_id)
    return ordered


def _exact_verdict(exact: Any, query: str, premise: Optional[Dict[str, Any]], decision: Optional[Dict[str, Any]]) -> Any:
    """The benchmark yes/no verdict: the hosted decision's when it ran (None when it found the
    question not settled), else the model's own, completed by the premise check."""
    if decision and decision.get("status") in ("decided", "not_settled"):
        return decision.get("verdict")
    return _exact_with_premise(exact, query, premise)


def _exact_with_premise(exact: Any, query: str, premise: Optional[Dict[str, Any]]) -> Any:
    """The benchmark yes/no verdict. When the model's own verdict field is not a yes or no (a noun
    such as "lithium", or a sentence), the verified premise check's stance gives it instead."""
    value = normalise_exact_answer(exact, query)
    if value in ("yes", "no") or not premise or premise.get("status") != "quote_verified":
        return value
    return {"supports": "yes", "refutes": "no"}.get(premise.get("stance"), value)


class SynthesisAgent:
    def __init__(self, client: LLMClient):
        self.client = client

    def _render(
        self,
        answer_data: Dict[str, Any],
        evidence_bundle: EvidenceBundle,
        shown_ids: Optional[set[str]] = None,
        removed: Optional[List[Dict[str, Any]]] = None,
    ) -> tuple[str, AnswerProvenance]:
        bundle_ids = {p.chunk_id for p in evidence_bundle.passages}
        allowed = bundle_ids if shown_ids is None else bundle_ids & set(shown_ids)
        cited = []
        rejected = []
        statements = []
        raw_evidence = answer_data.get("evidence_used") if isinstance(answer_data, dict) else []
        if not isinstance(raw_evidence, list):
            raw_evidence = []
        for item in raw_evidence:
            if isinstance(item, dict):
                chunk_id = str(item.get("chunk_id") or "").strip()
                use = str(item.get("use") or "supporting evidence")
            elif isinstance(item, str):
                chunk_id = item.strip()
                use = "supporting evidence"
            else:
                continue
            if chunk_id in allowed:
                if chunk_id not in cited:
                    cited.append(chunk_id)
                    statements.append({"chunk_id": chunk_id, "use": use})
            elif chunk_id:
                rejected.append(chunk_id)
        if not cited:
            answer = str(answer_data.get("answer") or "")
            for chunk_id in _inline_chunk_ids(answer, allowed):
                if chunk_id not in cited:
                    cited.append(chunk_id)
                    statements.append({"chunk_id": chunk_id, "use": _INLINE_CITATION_USE})
        if not cited:
            # The model cited nothing valid, but the claim check found the passage that supports
            # each sentence it kept. Cite those, saying how they were found.
            for chunk_id in answer_data.get("_matched_chunk_ids") or []:
                if chunk_id in allowed and chunk_id not in cited:
                    cited.append(chunk_id)
                    statements.append({"chunk_id": chunk_id, "use": _MATCHED_CITATION_USE})
        sections = [str(answer_data.get("answer", "")).strip()]
        if statements:
            sections.append("Evidence used:\n" + "\n".join(f"- {s['chunk_id']}: {s['use']}" for s in statements))
        else:
            sections.append("Evidence used: No valid retrieved chunk citations were provided by the model.")
        if answer_data.get("uncertainty"):
            sections.append(f"Uncertainty: {answer_data['uncertainty']}")
        risks = _text_items(answer_data.get("contraindications_risks"))
        # A list the checks cut items from must not read as the whole list.
        cut = sum(1 for item in removed or [] if item.get("field") == "contraindications_risks")
        heading = "Contraindications/risks"
        if cut and not answer_data.get("insufficient_evidence"):
            heading += f" (incomplete: {cut} item{'' if cut == 1 else 's'} withheld)"
        if risks:
            sections.append(f"{heading}:\n" + "\n".join(f"- {item}" for item in risks))
        elif heading.endswith("withheld)"):
            sections.append(f"{heading}: none kept.")
        next_steps = _text_items(answer_data.get("next_steps"))
        if next_steps:
            # Worded as points to weigh, not orders (UI audit F11): the clinician decides.
            sections.append("For the clinician to consider:\n" + "\n".join(f"- {item}" for item in next_steps))
        answer = ensure_cds_language("\n\n".join(part for part in sections if part))
        return answer, AnswerProvenance(
            statements=statements,
            cited_chunk_ids=cited,
            rejected_chunk_ids=rejected,
        )

    async def synthesize(
        self,
        query: str,
        evidence_bundle: EvidenceBundle,
        facet_coverage: Optional[List[FacetCoverage]] = None,
        safety_notes: Optional[List[str]] = None,
    ) -> tuple[str, AnswerProvenance]:
        rendered, provenance, _artifact = await self.synthesize_with_artifact(
            query, evidence_bundle, facet_coverage=facet_coverage, safety_notes=safety_notes
        )
        return rendered, provenance

    async def _checked(
        self, answer_data: Dict[str, Any], shown: List[CandidatePassage], query: str
    ) -> tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Drop questions, keep only sentences grounded in the shown passages, then claim-check them.

        Returns the answer, the removed sentences with their reasons, and the passage the claim
        check matched for each kept sentence (story S-basis-3).
        """
        shown_texts = [passage.text or "" for passage in shown]
        emr_texts = [p.text or "" for p in shown if p.source_type == SourceType.EMR]
        chart_texts = chart_texts_for_scores(query, emr_texts)
        original_answer = str(answer_data.get("answer") or "").strip()
        answer_data, questions = drop_questions(answer_data)
        answer_data, report = ground_answer(
            answer_data, shown_texts, [query, *computed_score_context(" ".join(chart_texts))]
        )
        risks = RiskNumbers(
            query,
            [p.text or "" for p in shown if p.source_type != SourceType.EMR],
            emr_texts,
        )
        answer_data, risk_numbers = risks.filter_answer(answer_data)
        removed = questions + report.removed + risk_numbers
        if settings.CLAIM_VERIFIER_ENABLED and str(answer_data.get("answer") or "").strip():
            verifier = get_verifier()
            answer_data, unsupported = await asyncio.to_thread(
                verify_answer, answer_data, shown_texts, verifier.support_and_sources, settings.CLAIM_VERIFIER_MIN_SUPPORT
            )
            removed = removed + unsupported
        sentence_support: List[Dict[str, Any]] = []
        matched = answer_data.pop("_matched_sources", None) if isinstance(answer_data, dict) else None
        if matched:
            answer_data["_matched_chunk_ids"] = list(
                dict.fromkeys(shown[m["index"]].chunk_id for m in matched if 0 <= m["index"] < len(shown))
            )
            sentence_support = [
                {"sentence": m["sentence"], "chunk_id": shown[m["index"]].chunk_id, "support": m["support"]}
                for m in matched
                if 0 <= m["index"] < len(shown)
            ]
        if original_answer and not str(answer_data.get("answer") or "").strip():
            answer_data = {"answer": UNGROUNDED_ANSWER, "insufficient_evidence": True}
            sentence_support = []
        return risks.label_study_figures(answer_data), removed, sentence_support

    async def _repair_verdict(
        self,
        messages: List[Dict[str, str]],
        schema: Dict[str, Any],
        first_reply: str,
        decision: Dict[str, Any],
        first: tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]],
        shown: List[CandidatePassage],
        query: str,
    ) -> tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Story S-verdict-3: the written answer contradicts the decided verdict. Ask the model once
        more, stating the verdict, and run the same grounding and claim checks on the rewrite. The
        decision is far more often right than the 7B's own verdict (0.945 against 0.753 on the
        balanced 200), so a text that still contradicts it is withheld rather than shown."""
        contradicting = str(first[0].get("answer") or "")
        retry = [
            *messages,
            {"role": "assistant", "content": first_reply},
            {"role": "user", "content": decision_prompt.REPAIR[decision.get("verdict")]},
        ]
        repaired: Optional[tuple[Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]] = None
        try:
            response = await self.client.call_llm(retry, json_schema=schema)
            answer_data = extract_json_object(str(response.get("content") or "").strip())
        except Exception as exc:  # noqa: BLE001 - a failed rewrite is withheld below
            logger.warning("Verdict repair failed: %s", type(exc).__name__)
            answer_data = None
        # Why a repair failed, so an evaluation can tell the model's refusals from the checks' removals.
        failure = "no_rewrite"
        if isinstance(answer_data, dict) and str(answer_data.get("answer") or "").strip() and not answer_data.get("insufficient_evidence"):
            repaired = await self._checked(answer_data, shown, query)
            failure = "checks_withheld" if repaired[0].get("insufficient_evidence") else ""
        elif isinstance(answer_data, dict):
            failure = "rewrite_abstained"
        agrees = None
        if repaired and not failure:
            rewritten = str(repaired[0].get("answer") or "")
            agrees = yes_no_decision.text_agreement(decision, rewritten)
            # A grounded rewrite that never opens with Yes or No still answers the question.
            # State the decided verdict rather than withhold the whole rewrite.
            if agrees is None and decision.get("verdict") in ("yes", "no") and rewritten.strip():
                lead = "Yes. " if decision["verdict"] == "yes" else "No. "
                repaired[0]["answer"] = lead + rewritten
                agrees = yes_no_decision.text_agreement(decision, repaired[0]["answer"])
            failure = "" if agrees else ("still_contradicts" if agrees is False else "no_verdict_stated")
        if not failure:
            decision["repair"] = "repaired"
            contradicted = {"sentence": contradicting[:500], "reason": "contradicts_decision", "repaired": True}
            return repaired[0], [contradicted, *first[1], *repaired[1]], repaired[2]
        decision["repair"] = "withheld"
        decision["repair_failure"] = failure
        contradicted = {"sentence": contradicting[:500], "reason": "contradicts_decision", "repaired": False}
        return {"answer": CONTRADICTED_ANSWER, "insufficient_evidence": True}, [contradicted, *first[1]], []

    async def synthesize_with_artifact(
        self,
        query: str,
        evidence_bundle: EvidenceBundle,
        facet_coverage: Optional[List[FacetCoverage]] = None,
        safety_notes: Optional[List[str]] = None,
        benchmark: bool = False,
    ) -> tuple[str, AnswerProvenance, AnswerArtifact]:
        coverage_text = "\n".join(
            f"- {row.facet}: {row.status} (LCB={row.lower_confidence_bound:.2f})"
            for row in (facet_coverage or evidence_bundle.facet_coverage)
        )
        backend = getattr(self.client, "backend", "")
        shown_ids: Optional[set[str]] = None
        if backend in _LOCAL_BACKENDS:
            evidence_text, shown = _bounded_local_evidence(evidence_bundle.passages)
            shown_ids = set(shown)
            shown_passages = [passage for passage in evidence_bundle.passages if passage.chunk_id in shown_ids]
            notes = "; ".join(str(note) for note in (safety_notes or []) if str(note or "").strip()) or "none"
            premise_passages = [(p.chunk_id, passage_for_model(p)) for p in shown_passages]
            user_content = (
                f"Query: {query}\n\nFacet coverage:\n{coverage_text}\n\n"
                f"Evidence:\n{evidence_text}\n\n"
                f"Valid chunk_ids: {_valid_chunk_id_line(shown_passages, ordered_ids=shown)}\n"
                f"Safety notes: {notes}\n\n"
                "Provide a clinician decision-support answer with answer, evidence_used "
                "(chunk_ids only from Valid chunk_ids), uncertainty, contraindications_risks, next_steps. "
                "Do not present autonomous diagnosis or treatment orders."
            )
        else:
            evidence_text = "\n\n".join(
                f"[{p.chunk_id}] {quote_untrusted(lead_with_caution(passage_for_model(p)))}"
                for p in prioritize_passages(list(evidence_bundle.passages))
            )
            premise_passages = [(p.chunk_id, passage_for_model(p)) for p in evidence_bundle.passages]
            user_content = (
                f"Query: {query}\n\nFacet coverage:\n{coverage_text}\n\n"
                f"Evidence:\n{evidence_text}\n\n"
                f"Safety notes: {safety_notes or []}\n\n"
                "Provide a clinician decision-support answer with answer, evidence_used "
                "(chunk_ids only from evidence), uncertainty, contraindications_risks, next_steps. "
                "Do not present autonomous diagnosis or treatment orders."
            )
        chart_for_score = " ".join(
            passage_for_model(p) for p in evidence_bundle.passages if p.source_type == SourceType.EMR
        )
        score_facts = computed_score_context(chart_for_score)
        if score_facts:
            user_content += (
                "\n\nValidated score computed from the chart facts: "
                + "; ".join(score_facts)
                + ". Use this figure. Do not invent a different patient score."
            )
        premise: Optional[Dict[str, Any]] = None
        decision: Optional[Dict[str, Any]] = None
        patient = None if yes_no_decision.applies(query, evidence_bundle.passages) else yes_no_decision.patient_request(query, evidence_bundle.passages)
        if yes_no_decision.applies(query, evidence_bundle.passages):
            decision = await yes_no_decision.decide_yes_no(query, evidence_bundle.passages)
            user_content += yes_no_decision.guidance(decision)
        elif patient:
            decision = await yes_no_decision.decide_yes_no(patient["question"], patient["passages"], facts=patient["facts"])
            user_content += yes_no_decision.guidance(decision)
        elif settings.PREMISE_CHECK_ENABLED and is_yes_no_question(query) and premise_passages:
            premise = await check_premise(self.client, query, evidence_text, premise_passages)
            user_content += guidance_line(premise)
        messages = [
            {"role": "system", "content": answer_prompt.SYSTEM},
            {"role": "user", "content": user_content},
        ]
        schema = answer_prompt.SCHEMA
        if benchmark:
            from app.services.prompts import benchmark as benchmark_prompt
            messages[-1]["content"] += benchmark_prompt.SYSTEM_SUFFIX
            schema = benchmark_prompt.SCHEMA
            if is_yes_no_question(query):
                # Without this the 7B filled the verdict with a noun ("lithium") or a sentence in
                # 15 of 114 answers. The model still chooses; only the form is fixed.
                schema = {**schema, "properties": {**schema["properties"], "exact_answer": {"type": "string", "enum": ["yes", "no"]}}}
        response = await self._generate(messages, schema)
        raw_content = str(response.get("content") or "").strip()
        try:
            answer_data = extract_json_object(raw_content)
        except Exception:
            answer_data = None
        def _empty_answer(data: Any) -> bool:
            return (
                isinstance(data, dict)
                and not str(data.get("answer") or "").strip()
                and not data.get("insufficient_evidence")
            )

        if backend not in _LOCAL_BACKENDS and (answer_data is None or _empty_answer(answer_data)):
            # A cut-off, malformed, or empty reply from a hosted model is retried once before it counts.
            # A reply cut at the output cap is retried with a larger cap: the same cap would cut it again.
            generation = response.get("generation") if isinstance(response, dict) else None
            cut_at_limit = isinstance(generation, dict) and generation.get("finish_reason") == "length"
            logger.warning(
                "Synthesis reply was unusable (%d chars, cut_at_limit=%s); retrying once",
                len(raw_content),
                cut_at_limit,
            )
            retry_kwargs = {"max_tokens": settings.SYNTHESIS_LENGTH_RETRY_MAX_TOKENS} if cut_at_limit else {}
            response = await self.client.call_llm(messages, json_schema=schema, **retry_kwargs)
            raw_content = str(response.get("content") or "").strip()
            try:
                answer_data = extract_json_object(raw_content)
            except Exception:
                answer_data = None
        if answer_data is None or _empty_answer(answer_data) or (
            backend in _LOCAL_BACKENDS
            and (not isinstance(answer_data, dict) or not str(answer_data.get("answer") or "").strip())
        ):
            answer_data = {
                "answer": "The model did not return a structured clinical answer.",
                "insufficient_evidence": True,
            }
        removed: List[Dict[str, Any]] = []
        # Story S-basis-3: the passage the claim check found for each kept answer sentence, so the
        # clinician can see which passage backs which statement.
        sentence_support: List[Dict[str, Any]] = []
        model_insufficient = bool(isinstance(answer_data, dict) and answer_data.get("insufficient_evidence"))
        written = str(answer_data.get("answer") or "").strip() if isinstance(answer_data, dict) else ""
        # The gate already accepted the passages. A model flag alone must not hide a grounded answer.
        if isinstance(answer_data, dict) and (not model_insufficient or written):
            shown = [
                passage
                for passage in evidence_bundle.passages
                if shown_ids is None or passage.chunk_id in shown_ids
            ]
            progress.status("checking_answer")
            answer_data, removed, sentence_support = await self._checked(answer_data, shown, query)
            if (
                decision
                and not answer_data.get("insufficient_evidence")
                and yes_no_decision.text_agreement(decision, str(answer_data.get("answer") or "")) is False
            ):
                answer_data, removed, sentence_support = await self._repair_verdict(
                    messages, schema, raw_content, decision, (answer_data, removed, sentence_support), shown, query
                )
            kept = str(answer_data.get("answer") or "").strip()
            fallback = "The model did not return a structured clinical answer."
            if model_insufficient and kept and kept not in {UNGROUNDED_ANSWER, fallback}:
                answer_data["insufficient_evidence"] = False
            answer_data = attach_computed_score(
                answer_data,
                query,
                chart_texts_for_scores(query, [p.text or "" for p in shown if p.source_type == SourceType.EMR]),
            )
        elif isinstance(answer_data, dict):
            shown = [
                passage
                for passage in evidence_bundle.passages
                if shown_ids is None or passage.chunk_id in shown_ids
            ]
            answer_data = attach_computed_score(
                answer_data,
                query,
                chart_texts_for_scores(query, [p.text or "" for p in shown if p.source_type == SourceType.EMR]),
            )
        rendered, provenance = self._render(answer_data, evidence_bundle, shown_ids=shown_ids, removed=removed)
        provenance.unsupported_claims = removed
        ideal = " ".join(str(answer_data.get("ideal_answer") or answer_data.get("answer") or "").split()[:200]) if benchmark else None
        artifact = AnswerArtifact(
            content=str(answer_data.get("answer") or ""),
            rendered_text=rendered,
            exact_answer=_exact_verdict(answer_data.get("exact_answer"), query, premise, decision) if benchmark else None,
            ideal_answer=ideal,
            cited_chunk_ids=provenance.cited_chunk_ids,
            abstained=bool(answer_data.get("insufficient_evidence", False)),
            premise_check=premise,
            decision_check=(
                {
                    **decision,
                    # A withheld answer has no verdict to agree with ("No sentence ..." is not a "no").
                    "text_agrees": None
                    if answer_data.get("insufficient_evidence")
                    else yes_no_decision.text_agreement(decision, str(answer_data.get("answer") or "")),
                }
                if decision
                # A yes/no question the hosted check did not read says so, so the page can tell the
                # clinician the verdict is the local model's alone.
                else yes_no_decision.not_checked(query, evidence_bundle.passages)
            ),
            generation=response.get("generation") if isinstance(response, dict) else None,
            sentence_support=sentence_support or None,
        )
        return rendered, provenance, artifact

    async def _generate(
        self,
        messages: List[Dict[str, str]],
        schema: Dict[str, Any],
    ) -> Dict[str, Any]:
        stream = getattr(self.client, "stream_llm", None)
        backend = getattr(self.client, "backend", "")
        # The local 7B returns one JSON completion. Asking it to stream yields no SSE text and then
        # generates the same answer a second time.
        if backend in _LOCAL_BACKENDS or not (progress.active() and callable(stream)):
            return await self.client.call_llm(messages, json_schema=schema)
        # Read the model stream so generation can be cancelled, but do not show a sentence
        # until grounding, the claim check and the medication rules have finished.
        chunks: List[str] = []
        info: Dict[str, Any] = {}
        async for chunk in stream(messages, json_schema=flag_first(schema), info=info):
            chunks.append(chunk)
        content = "".join(chunks).strip()
        if not content:
            return await self.client.call_llm(messages, json_schema=schema)
        # The same finish reason a plain call reports, so a reply cut at the cap is retried the same way.
        return {
            "content": content,
            "generation": {
                "finish_reason": info.get("finish_reason"),
                "response_format_dropped": bool(info.get("response_format_dropped")),
            },
        }
