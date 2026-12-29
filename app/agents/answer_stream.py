"""Read whole answer sentences out of a JSON reply while the model is still writing it.

Sentences are cut with the splitter the answer checks use, so each one can be checked on its own
before a clinician sees it. Nothing is released until the reply has said that the evidence is
sufficient: text the model goes on to disown must not reach the page first.
"""

from __future__ import annotations

import json
import re
from typing import Any, Dict, List

from app.safety.grounding import split_sentences

_ANSWER_KEY = re.compile(r'"answer"\s*:\s*"')
_INSUFFICIENT = re.compile(r'"insufficient_evidence"\s*:\s*(true|false)')
_PARTIAL_ESCAPE = re.compile(r"\\(?:u[0-9a-fA-F]{0,3})?$")


def flag_first(schema: Dict[str, Any]) -> Dict[str, Any]:
    """The same schema with insufficient_evidence listed first, so models tend to write it first."""
    props = schema.get("properties") or {}
    if "insufficient_evidence" not in props:
        return schema
    ordered = {"insufficient_evidence": props["insufficient_evidence"], **props}
    return {**schema, "properties": ordered}


def _string_prefix(raw: str) -> tuple[str, bool]:
    """Decode the JSON string that starts at raw[0]. Returns the text so far and whether it closed."""
    end = 0
    closed = False
    while end < len(raw):
        if raw[end] == "\\":
            end += 2
            continue
        if raw[end] == '"':
            closed = True
            break
        end += 1
    body = raw[:end]
    if not closed:
        trailing = len(body) - len(body.rstrip("\\"))
        partial = _PARTIAL_ESCAPE.search(body)
        if partial and (trailing % 2 == 1 or partial.group(0) != "\\"):
            body = body[: partial.start()]
    try:
        text = json.loads(f'"{body}"', strict=False)
    except json.JSONDecodeError:
        return "", closed
    if not closed and text and "\ud800" <= text[-1] <= "\udbff":
        text = text[:-1]
    return text, closed


class AnswerSentences:
    """Feed reply chunks in; get back the answer sentences that are now complete."""

    def __init__(self) -> None:
        self._raw = ""
        self._sent = 0

    def feed(self, chunk: str) -> List[str]:
        self._raw += chunk or ""
        flag = _INSUFFICIENT.search(self._raw)
        if flag is None or flag.group(1) == "true":
            return []
        start = _ANSWER_KEY.search(self._raw)
        if start is None:
            return []
        text, closed = _string_prefix(self._raw[start.end():])
        sentences = split_sentences(text)
        # The last sentence may still be growing until the string closes.
        ready = sentences if closed else sentences[:-1]
        fresh = ready[self._sent:]
        self._sent = max(self._sent, len(ready))
        return fresh
