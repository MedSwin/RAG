"""A model step that words a chart patient's question the way the evidence ranker can read it.

Its reply is used only to rank passages, never shown or treated as a fact. Each passage keeps the
higher of its scores, and the evidence gate still reads the clinician's own question. The step
fails open: with no usable reply the search is as it was.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Optional

from app.core.config import settings
from app.medswin.topical import _must_appear, key_terms
from app.safety.drug_rules import find_drugs
from app.safety.untrusted import quote_untrusted
from app.services.prompts import search_question as prompt

logger = logging.getLogger(__name__)

_MAX_WORDS = 35
_LOCAL_BACKENDS = frozenset({"medswin_local", "local_http"})


def _usable(reply: str, question: str, chart: str) -> Optional[str]:
    line = next((part.strip() for part in reply.splitlines() if part.strip()), "").strip("\"' ")
    if not 3 <= len(line.split()) <= _MAX_WORDS:
        return None
    # The reply may not bring in a drug neither text named, nor swap or drop one the question asks about.
    source = f"{question}\n{chart}".lower()
    known = set(find_drugs(question)) | set(find_drugs(chart))
    if any(drug not in known and drug not in source for drug in find_drugs(line)):
        return None
    asked = question.rsplit("Follow-up:", 1)[-1]
    if any(_must_appear(term) and term not in line.lower() for term in key_terms(asked)):
        return None
    return line


async def search_question(client: Any, question: str, chart: str) -> Optional[str]:
    """One short search question carrying the chart fact that decides the answer, or None."""
    if not settings.SEARCH_REWRITE_ENABLED or not chart:
        return None
    messages = [
        {"role": "system", "content": prompt.SYSTEM},
        {"role": "user", "content": f"Chart: {quote_untrusted(chart)}\nQuestion: {quote_untrusted(question)}"},
    ]
    # A hosted reasoning route spends tokens before it writes; a local model given that many would ramble.
    max_tokens = 96 if getattr(client, "backend", "") in _LOCAL_BACKENDS else 2048
    try:
        response = await asyncio.wait_for(
            client.call_llm(messages, temperature=0.0, max_tokens=max_tokens),
            timeout=settings.SEARCH_REWRITE_TIMEOUT_S,
        )
    except Exception as exc:  # noqa: BLE001 - the step only adds a wording; the search goes on without it
        logger.warning("Search question step failed: %s", type(exc).__name__)
        return None
    return _usable(str(response.get("content") or ""), question, chart)
