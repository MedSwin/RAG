"""Premise check: a model step that reads the evidence against a yes/no question's claim first.

See app/services/prompts/premise.py for why. The step fails open: when the model's reply is
unusable, or its quote is not in the evidence, synthesis runs as before and the trace says so.
"""

from __future__ import annotations

import logging
import re
from difflib import SequenceMatcher
from typing import Any, Dict, List, Optional, Sequence, Tuple

from app.safety.deidentify import has_lower_given_name
from app.safety.untrusted import quote_untrusted
from app.services.prompts import premise as premise_prompt
from app.services.prompts.structured import extract_json_object

logger = logging.getLogger(__name__)

_YN_START = re.compile(
    r"^\s*(?:is|are|was|were|does|do|did|can|could|has|have|had|will|would|should|may)\b", re.IGNORECASE
)
_TOKEN = re.compile(r"[a-z0-9]+")
_NEGATION = frozenset("no not never none neither nor without cannot".split())
# The quote must match a run of passage words in order at this ratio. A 7B copies with small slips
# (a dropped article, a changed hyphen), so exact matching would reject most honest quotes; a
# bag-of-words match accepted "did slow" against "did not slow" and words stitched from anywhere.
_QUOTE_MATCH = 0.85
_MIN_QUOTE_WORDS = 5


_WH_OR_REQUEST = re.compile(
    r"^\s*(?:what|which|who|whom|whose|when|where|why|how|list|name|give|describe|tell|summari[sz]e|explain)\b",
    re.IGNORECASE,
)
# A framing clause before the question: "A 45 year old woman asks: does ...", "For my patient, is ...".
_LEAD_IN_COLON = re.compile(r"^\s*[^?\n]{1,200}?:\s+(?=\S)")
_LEAD_IN_COMMA = re.compile(
    r"^\s*(?:for|given|in|as|with|regarding|about|if|assuming|suppose)\b[^?\n:]{0,200}?,\s+(?=\S)",
    re.IGNORECASE,
)


def _without_lead_in(text: str) -> str:
    """The question after any framing clause. A text that already starts with the auxiliary is kept whole,
    so "Is X: a factor?" is not cut at its colon."""
    for _ in range(3):
        if _YN_START.match(text):
            break
        match = _LEAD_IN_COLON.match(text) or _LEAD_IN_COMMA.match(text)
        if not match:
            break
        text = text[match.end():]
    return text


# Titlecase words that only open a framing clause. Any other one there may be a person's name.
_LEAD_IN_OPENERS = frozenset("For Given In As With Regarding About If Assuming Suppose After Before Among When".split())
# Population names are not a person's name. Without these, one patient group would get a different check.
_POPULATION_WORDS = frozenset(
    "Aboriginal Torres Strait Islander Islanders Indigenous First Nations Pacific Pasifika Asian African "
    "European Caucasian Hispanic Latino Latina Jewish Muslim Christian Hindu Sikh Buddhist Australian "
    "Australians American Americans Canadian British Irish Chinese Japanese Korean Vietnamese Filipino Indian "
    "Pakistani Bangladeshi Sri Lankan Thai Indonesian Malaysian Arab Arabic Lebanese Iraqi Iranian Afghan "
    "Turkish Greek Italian German French Sudanese Somali Ethiopian Nigerian Samoan Tongan Fijian Melanesian "
    "Polynesian Black White South North East West Middle Eastern Western Southern Northern "
    "Pregnant Elderly Older Young Female Male Women Men Adults Children Patients People Type".split()
) | {"Māori", "Maori"}


def lead_in_may_name_someone(query: str) -> bool:
    """True when the framing clause before a yes/no question holds a Titlecase word, as in
    "For John Citizen, is ...?". All-capital terms such as COPD do not count."""
    text = query or ""
    lead = text[: len(text) - len(_without_lead_in(text))]
    known = _LEAD_IN_OPENERS | _POPULATION_WORDS
    return has_lower_given_name(lead) or any(
        word[0].isupper() and any(c.islower() for c in word[1:]) and word not in known
        for word in re.findall(r"[^\W\d_]+", lead)
    )


def is_yes_no_question(query: str) -> bool:
    """A question that a yes or no answers. "Can you list..." is a request, not a yes/no question;
    "Are there any trials of X?" is one (BioASQ asks it that way). A framing clause before the
    question ("For my patient, is ...?") does not change that; a what/which/how/list question stays
    out whatever its framing."""
    text = query or ""
    if _WH_OR_REQUEST.match(text):
        return False
    body = _without_lead_in(text)
    if re.match(r"^\s*(?:can|could|would) you\b", body, re.IGNORECASE):
        return False
    return bool(_YN_START.match(body))


def _tokens(text: str) -> List[str]:
    text = re.sub(r"n't\b", " not", (text or "").lower())
    return _TOKEN.findall(text)


def _best_window(quote: List[str], passage: List[str]) -> Tuple[float, List[str]]:
    """The passage run, of the quote's length give or take two words, most like the quote."""
    best = (0.0, [])
    n = len(quote)
    for size in range(max(1, n - 2), n + 3):
        for start in range(0, max(1, len(passage) - size + 1)):
            window = passage[start:start + size]
            ratio = SequenceMatcher(None, quote, window, autojunk=False).ratio()
            if ratio > best[0]:
                best = (ratio, window)
    return best


def locate_quote(quote: str, passages: Sequence[Tuple[str, str]], preferred: str = "") -> Optional[str]:
    """Return the chunk id of the shown passage that contains the quote, or None.

    passages are (chunk_id, text) pairs. The quote must match a run of the passage's words in
    order, and carry the same negations as that run, so a quote that drops or adds "not" is not
    found. The model's own chunk id is tried first; a quote found in another shown passage is
    credited to that passage instead.
    """
    words = _tokens(quote)
    if len(words) < _MIN_QUOTE_WORDS:
        return None
    ordered = sorted(passages, key=lambda item: item[0] != preferred)
    for chunk_id, text in ordered:
        ratio, window = _best_window(words, _tokens(text))
        if ratio < _QUOTE_MATCH:
            continue
        if sorted(w for w in words if w in _NEGATION) != sorted(w for w in window if w in _NEGATION):
            continue
        return chunk_id
    return None


async def check_premise(
    client: Any,
    query: str,
    evidence_text: str,
    passages: Sequence[Tuple[str, str]],
) -> Dict[str, Any]:
    """Ask the model whether the evidence supports the question's claim.

    Returns a record for the trace with status "quote_verified" (the quote is in the evidence;
    the stance itself is the model's judgement and is measured in the evals, not checked here),
    "unverified_quote", "invalid" or "error", plus the claim, quote, chunk_id and stance.
    """
    messages = [
        {"role": "system", "content": premise_prompt.SYSTEM},
        {
            "role": "user",
            "content": (
                f"Question: {query}\n\nEvidence:\n{quote_untrusted(evidence_text)}\n\n"
                "Return JSON with claim (the claim the question assumes), quote (one sentence copied "
                "from the evidence), chunk_id (the passage it came from) and stance."
            ),
        },
    ]
    try:
        response = await client.call_llm(messages, json_schema=premise_prompt.SCHEMA, max_tokens=200)
        data = extract_json_object(str(response.get("content") or ""))
    except Exception as exc:  # noqa: BLE001 - the step is advisory; synthesis goes on without it
        logger.warning("Premise check failed: %s", type(exc).__name__)
        return {"status": "error"}
    if not isinstance(data, dict):
        return {"status": "invalid"}
    stance = str(data.get("stance") or "").strip().lower()
    record = {
        "claim": str(data.get("claim") or "")[:300],
        "quote": str(data.get("quote") or "")[:600],
        "chunk_id": str(data.get("chunk_id") or ""),
        "stance": stance,
    }
    if stance not in premise_prompt.GUIDANCE:
        return {"status": "invalid", **record}
    if stance != "not_addressed":
        located = locate_quote(record["quote"], passages, preferred=record["chunk_id"])
        if located is None:
            return {"status": "unverified_quote", **record}
        record["chunk_id"] = located
    return {"status": "quote_verified", **record}


def guidance_line(check: Dict[str, Any]) -> str:
    """The note added to the synthesis prompt for a verified check, or an empty string."""
    if check.get("status") != "quote_verified":
        return ""
    stance = check["stance"]
    line = f"\n\nEvidence check done before this answer: {premise_prompt.GUIDANCE[stance]}."
    if stance != "not_addressed":
        line += f' Key passage [{check["chunk_id"]}]: "{check["quote"][:300]}"'
    return line + " Begin the answer by saying whether the evidence supports the question's claim."
