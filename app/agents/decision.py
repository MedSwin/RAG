"""Yes/no decisions from FreeRouter's Decisions API, with the local 7B writing the answer.

The local 7B's yes/no judgement is near chance: 0.59 when answered on the balanced 200, and 19 of
34 when asked to read the evidence first (EVALUATION.md, 12 December 2026). FreeRouter's
`fr-decider`, asked the same question on the same evidence, was right in 112 of 122 decisive
answers, and in 104 of 110 when its chosen answer had probability 0.8 or more. On the 51 it did not
call, both it and the 7B were at chance, so the verdict there is withheld.

What leaves the machine (ADR 0006): the question and up to six evidence passages, PHI-redacted.
A patient-specific question is sent without its chart (ADR 0006 amendment, 13 December 2026): the chart
is read here, reduced to a fixed list of facts (age band, sex, current medicines, allergies), and only
that list leaves. When nothing can be extracted, or the question carries a name from the chart, the
question stays with the local model.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Sequence

import httpx

from app.core.config import settings
from app.safety import drug_rules
from app.safety.patient_text import is_patient_linked, question_for_decider
from app.safety.untrusted import quote_untrusted
from app.services.medswin.governance import redact_phi_text
from app.services.prompts import decision as prompt

logger = logging.getLogger(__name__)

_RETRYABLE = {408, 429, 500, 502, 503, 504}


def decision_available() -> bool:
    """On, and FreeRouter is configured. Without a key the step is off, and the stamp says so."""
    return bool(settings.DECISION_MODEL_ENABLED and settings.FREE_ROUTER_API_URL and settings.FREE_ROUTER_API_KEY)


def _evidence(passages: Sequence[Any]) -> str:
    ranked = sorted(passages, key=lambda p: -float(getattr(p, "calibrated_score", None) or 0.0))
    return "\n\n".join(
        f"[{i + 1}] {quote_untrusted(redact_phi_text((getattr(p, 'text', '') or '')[: prompt.PASSAGE_CHARS]))}"
        for i, p in enumerate(ranked[: prompt.PASSAGES])
    )


def verdict_of(answer: Dict[str, Any]) -> tuple[Optional[str], float, Dict[str, float]]:
    """The verdict (yes, no or None when not settled), its probability and every choice's probability."""
    probabilities = {
        str(item.get("value")): float(item.get("probability") or 0.0)
        for item in (answer.get("probabilities") or [])
        if isinstance(item, dict)
    }
    choice = str(answer.get("choice") or "")
    probability = probabilities.get(choice, 0.0)
    verdict = {"supports": "yes", "refutes": "no"}.get(choice)
    if verdict and probability < settings.DECISION_MIN_PROBABILITY:
        verdict = None
    return verdict, probability, probabilities


_CHART_MARK = "\n\nPatient chart:"
_CHART_END = "\nThe patient chart is context."
_AGE = re.compile(r"\b(\d{1,3})[\s-]*(?:year[\s-]*old|yo|y/o|yrs?\b|years?\s+old)|\baged?\s+(\d{1,3})\b", re.IGNORECASE)
_SEX = re.compile(r"\b(female|woman|man|male|boy|girl)\b", re.IGNORECASE)
_NAME_LINE = re.compile(r"(?im)^\W*(?:patient\s+)?(?:name|next\s+of\s+kin|nok|gp|doctor|carer|guardian)\s*[:\-]\s*(.+)$")


def split_patient_query(query: str) -> tuple[str, str]:
    """The clinician's question and the chart that the orchestrator appended to it ("" when none)."""
    text = query or ""
    if _CHART_MARK not in text:
        return text, ""
    question, rest = text.split(_CHART_MARK, 1)
    return question.strip(), rest.split(_CHART_END, 1)[0].strip()


def patient_facts(chart: str, today: Optional[Any] = None) -> Optional[str]:
    """An identifier-free list of what the decision may be given about the patient, read locally:
    age in a ten-year band, sex, current medicines and allergies as generic names. None when none of
    it could be read, because a decision without the patient would ignore the patient."""
    lines: List[str] = []
    found = _AGE.search(chart or "")
    age = int(next(g for g in found.groups() if g)) if found else None
    if age is not None and 0 <= age <= 120:
        lines.append(f"- Age: {age // 10 * 10}-{age // 10 * 10 + 9}")
    sex = _SEX.search(chart or "")
    if sex:
        lines.append(f"- Sex: {'female' if sex.group(1).lower() in ('female', 'woman', 'girl') else 'male'}")
    medicines = drug_rules.find_drugs(chart or "", today=today)
    if medicines:
        lines.append(f"- Current medicines: {', '.join(medicines)}")
    allergens = sorted({d for phrase in drug_rules.chart_allergies(chart or "") for d in drug_rules.find_drugs(phrase, skip_negated=False)})
    if allergens:
        lines.append(f"- Allergies: {', '.join(allergens)}")
    return "\n".join(lines) if lines else None


def question_names_the_patient(question: str, chart: str) -> bool:
    """True when the question repeats a word from a name, next-of-kin or GP line of the chart."""
    lowered = (question or "").lower()
    # A name already replaced by a marker is no longer in the question.
    for line in _NAME_LINE.findall(re.sub(r"\[REDACTED_\w+\]", "", chart or "")):
        for word in re.findall(r"[A-Za-z][A-Za-z'\-]{2,}", line):
            if re.search(rf"(?<![a-z]){re.escape(word.lower())}(?![a-z])", lowered):
                return True
    return False


def patient_request(query: str, passages: Sequence[Any]) -> Optional[Dict[str, Any]]:
    """What may be sent for a patient-specific yes/no question: {"question", "facts", "passages"}, or
    None when it must stay with the local model (ADR 0006 amendment)."""
    from app.agents.premise import is_yes_no_question

    if not (decision_available() and settings.DECISION_PATIENT_FACTS_ENABLED):
        return None
    question, chart = split_patient_query(query)
    evidence = [p for p in passages if not _is_chart_passage(p)]
    if not chart and len(evidence) == len(list(passages)):
        return None  # not a patient-specific question
    if not is_yes_no_question(question) or not evidence or len(question) > 400:
        return None
    facts = patient_facts(chart)
    if not facts or question_names_the_patient(question, chart):
        return None
    return {"question": question, "facts": facts, "passages": evidence}


def _is_chart_passage(passage: Any) -> bool:
    return str(getattr(getattr(passage, "source_type", ""), "value", getattr(passage, "source_type", ""))).upper() == "EMR"


async def decide_yes_no(
    query: str,
    passages: Sequence[Any],
    transport: Optional[httpx.AsyncBaseTransport] = None,
    facts: Optional[str] = None,
) -> Dict[str, Any]:
    """Return {"status": decided|not_settled|error, "verdict", "choice", "probability", ...}.

    `query` must be the clinician's question without the patient chart. An error leaves the
    verdict to the local model, and the caller flags degraded_mode.decision.
    """
    body = {
        "model": settings.DECISION_MODEL,
        "input": (
            f"QUESTION: {question_for_decider(query)}\n\n"
            + (f"PATIENT FACTS:\n{facts}\n\n" if facts else "")
            + f"EVIDENCE:\n{_evidence(passages)}"
        ),
        "questions": [{"type": "choice", "name": "stance", "instructions": prompt.INSTRUCTIONS, "choices": prompt.CHOICES}],
    }
    url = f"{str(settings.FREE_ROUTER_API_URL).rstrip('/')}/decisions"
    headers = {"Authorization": f"Bearer {settings.FREE_ROUTER_API_KEY}"}
    error = "no attempt"
    async with httpx.AsyncClient(timeout=settings.DECISION_TIMEOUT_S, transport=transport) as client:
        for attempt in range(2):
            try:
                resp = await client.post(url, json=body, headers=headers)
            except httpx.HTTPError as exc:
                error = type(exc).__name__
                continue
            if resp.status_code == 200:
                try:
                    answer = resp.json()["answers"][0]
                except (ValueError, KeyError, IndexError, TypeError):
                    error = "unusable response"
                    break
                verdict, probability, probabilities = verdict_of(answer)
                return {
                    "status": "decided" if verdict else "not_settled",
                    "verdict": verdict,
                    "choice": answer.get("choice"),
                    "probability": round(probability, 3),
                    "probabilities": {k: round(v, 3) for k, v in probabilities.items()},
                    "confidence": answer.get("confidence"),
                    "model": settings.DECISION_MODEL,
                    "resolved_model": resp.headers.get("x-freerouter-resolved-model"),
                    "min_probability": settings.DECISION_MIN_PROBABILITY,
                    **({"basis": "patient_facts"} if facts else {}),
                }
            error = f"HTTP {resp.status_code}"
            if resp.status_code not in _RETRYABLE:
                break
    logger.warning("Decision model unavailable: %s", error)
    return {"status": "error", "verdict": None, "error": error, "model": settings.DECISION_MODEL}


def applies(query: str, passages: Sequence[Any]) -> bool:
    """A general yes/no question with no patient chart in the prompt or the evidence."""
    from app.agents.premise import is_yes_no_question, lead_in_may_name_someone

    if not decision_available() or not is_yes_no_question(query):
        return False
    # Redaction does not find every name, so a framing clause that may hold one stays local.
    if lead_in_may_name_someone(query):
        return False
    if "\n\nPatient chart:" in query:
        return False
    # A passage tagged to a patient is patient text whatever its source type.
    return not any(is_patient_linked(getattr(p, "source_type", ""), getattr(p, "patient_id", None)) for p in passages)


def not_checked(query: str, passages: Sequence[Any]) -> Optional[Dict[str, Any]]:
    """For a yes/no question the hosted check did not read, why: the clinician is told the verdict
    is the local model's alone (its yes/no is near chance, EVALUATION.md). None for other questions."""
    from app.agents.premise import is_yes_no_question

    if not is_yes_no_question(query):
        return None
    patient = "\n\nPatient chart:" in query or any(
        str(getattr(getattr(p, "source_type", ""), "value", getattr(p, "source_type", ""))).upper() == "EMR" for p in passages
    )
    reason = "patient_specific" if patient else "check_off"
    return {"status": "not_checked", "reason": reason, "verdict": None}


def guidance(decision: Optional[Dict[str, Any]]) -> str:
    """The note for the answer prompt; nothing when the decision failed."""
    if not decision or decision.get("status") not in ("decided", "not_settled"):
        return ""
    return prompt.GUIDANCE[decision.get("verdict")]


_LEAD = re.compile(r"^\s*[*_\"']*(yes|no)[*_\"']*(?:\s*[.,;:!]|\s*[\u2013\u2014]|\s+-|\s*$)", re.IGNORECASE)


def lead_verdict(text: str) -> Optional[str]:
    """'yes' or 'no' when the answer opens with one as a verdict ("No.", "Yes, ...", "**No** -"),
    else None. "No trial compared these doses" and "No-one ..." open with the word, not a verdict."""
    match = _LEAD.match(text or "")
    return match.group(1).lower() if match else None


def text_agreement(decision: Optional[Dict[str, Any]], answer_text: str) -> Optional[bool]:
    """Whether the written answer follows the decision. None when there is nothing to compare."""
    if not decision or decision.get("status") not in ("decided", "not_settled"):
        return None
    lead = lead_verdict(answer_text)
    verdict = decision.get("verdict")
    if verdict is None:
        return lead is None
    return lead == verdict if lead else None


__all__: List[str] = [
    "applies", "decide_yes_no", "decision_available", "guidance", "not_checked", "patient_facts", "patient_request",
    "question_names_the_patient", "split_patient_query", "text_agreement", "verdict_of",
]
