"""Yes/no decisions from FreeRouter's Decisions API, with the local 7B writing the answer.

The local 7B's yes/no judgement is near chance: 0.59 when answered on the balanced 200, and 19 of
34 when asked to read the evidence first (EVALUATION.md, 12 December 2026). FreeRouter's
`fr-decider`, asked the same question on the same evidence, was right in 112 of 122 decisive
answers, and in 104 of 110 when its chosen answer had probability 0.8 or more. On the 51 it did not
call, both it and the 7B were at chance, so the verdict there is withheld.

What leaves the machine (ADR 0006): the question and up to six evidence passages, PHI-redacted.
Patient-specific questions are not sent: the chart would leave the machine, and a decision made
without it could contradict the patient's own results. Those stay with the local model.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Dict, List, Optional, Sequence

import httpx

from app.core.config import settings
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
        f"[{i + 1}] {redact_phi_text((getattr(p, 'text', '') or '')[: prompt.PASSAGE_CHARS])}"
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


async def decide_yes_no(query: str, passages: Sequence[Any], transport: Optional[httpx.AsyncBaseTransport] = None) -> Dict[str, Any]:
    """Return {"status": decided|not_settled|error, "verdict", "choice", "probability", ...}.

    `query` must be the clinician's question without the patient chart. An error leaves the
    verdict to the local model, and the caller flags degraded_mode.decision.
    """
    body = {
        "model": settings.DECISION_MODEL,
        "input": f"QUESTION: {redact_phi_text(query)}\n\nEVIDENCE:\n{_evidence(passages)}",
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
                }
            error = f"HTTP {resp.status_code}"
            if resp.status_code not in _RETRYABLE:
                break
    logger.warning("Decision model unavailable: %s", error)
    return {"status": "error", "verdict": None, "error": error, "model": settings.DECISION_MODEL}


def applies(query: str, passages: Sequence[Any]) -> bool:
    """A general yes/no question with no patient chart in the prompt or the evidence."""
    from app.agents.premise import is_yes_no_question

    if not decision_available() or not is_yes_no_question(query):
        return False
    if "\n\nPatient chart:" in query:
        return False
    return not any(str(getattr(getattr(p, "source_type", ""), "value", getattr(p, "source_type", ""))).upper() == "EMR" for p in passages)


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


__all__: List[str] = ["applies", "decide_yes_no", "decision_available", "guidance", "not_checked", "text_agreement", "verdict_of"]
