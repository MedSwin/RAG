"""Thin final-generation schema used only when SYSTEM_EVAL_MODE is enabled."""

import re

SYSTEM_SUFFIX = """
For this benchmark request, additionally return `exact_answer` and
`ideal_answer`. For a yes/no question `exact_answer` is exactly "yes" or "no".
For a factoid question it is a short phrase naming the entity asked for, and for
a list question an array of such phrases. Never put a full sentence in it. `ideal_answer` must be a concise substantive answer no longer
than 200 words. Do not change retrieval, evidence selection, or policy.
"""

SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "exact_answer": {},
        "ideal_answer": {"type": "string"},
        "evidence_used": {"type": "array", "items": {"type": "object"}},
        "uncertainty": {"type": "string"},
        "contraindications_risks": {"type": "array", "items": {"type": "string"}},
        "next_steps": {"type": "array", "items": {"type": "string"}},
        "insufficient_evidence": {"type": "boolean"},
    },
    "required": ["answer", "exact_answer", "ideal_answer", "evidence_used", "uncertainty", "contraindications_risks", "next_steps", "insufficient_evidence"],
    "additionalProperties": True,
}


_YN_START = re.compile(r"^\s*(?:is|are|was|were|does|do|did|can|could|has|have|had|will|would|should|may)\b", re.IGNORECASE)
_NEGATION = re.compile(r"\b(?:no|not|never|none|neither|nor|without|cannot|isn't|aren't|doesn't|don't|didn't|ineffective|unlikely|invalid|false|incorrect|unsafe)\b|n't\b", re.IGNORECASE)
_WORD = re.compile(r"[a-z0-9]+")
_AFFIRMATIVE = frozenset("effective valid true correct safe necessary required beneficial significant".split())


def normalise_exact_answer(exact, question: str):
    """Make a yes/no question's exact_answer exactly "yes" or "no" when it plainly says so.

    A 7B model often answers "Effective", "Valid" or a restating sentence. A negated reply maps to "no". A listed bare affirmative such as "Effective", or an affirmative
    reply that restates the question, maps to "yes". Anything else is left as it was, so no verdict is invented.
    """
    if not _YN_START.match(question or ""):
        return exact
    value = exact[0] if isinstance(exact, list) and exact else exact
    if not isinstance(value, str) or not value.strip():
        return exact
    text = value.strip().lower().rstrip(".")
    if text in ("yes", "no"):
        return text
    if re.fullmatch(r"(?:yes|no)\b.*", text):
        return text.split()[0].strip(",.;:")
    if _NEGATION.search(text):
        return "no"
    if text in _AFFIRMATIVE:
        return "yes"
    if re.search(r"\b(?:unclear|unknown|uncertain|insufficient|inconclusive|unsure|mixed)\b", text):
        return exact
    asked = {w for w in _WORD.findall((question or "").lower()) if len(w) > 3}
    said = {w for w in _WORD.findall(text) if len(w) > 3}
    if asked and len(asked & said) >= 2:
        return "yes"
    return exact
