"""Which patient identifiers one request must keep out of its hosted model calls (ADR 0007).

Each pipeline calls ``start`` once per request. When generation is hosted, it reads the names in the
patient's chart; the prompt builders then pass patient text through the functions below. When every
model runs on this machine nothing is recorded and the text keeps its dates and places.

The names live in a context variable, so concurrent requests never see each other's. They are
identifiers: never log, trace or return them.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any, Dict, List, Optional, Tuple

from app.core.config import settings
from app.safety.deidentify import collect_identifiers, deidentify_patient_text, redact_phi_text, remove_known_names
from app.safety.drug_rules import find_drugs

_LOCAL_BACKENDS = {"medswin_local", "local_http"}
# Names are usually on the oldest chart row and rows come newest first, so read far past the prompt's three.
_CHART_ROWS = 500

# None: the text stays on this machine. A tuple, even an empty one: it is bound for a hosted model.
_names: ContextVar[Optional[Tuple[str, ...]]] = ContextVar("medswin_patient_names", default=None)


def is_hosted(backend: Optional[str]) -> bool:
    """``LLMClient`` always names its backend. In cloud mode the search query leaves the machine too."""
    return bool(backend) and (backend not in _LOCAL_BACKENDS or bool(settings.CLOUD_MODE))


async def start(backend: Optional[str], patient_id: Optional[str], org_id: str, chunk_repo: Any = None) -> None:
    """Record the names this request must not send. Raises when the chart cannot be read: without its
    names the question cannot be checked, so the request must stop rather than send it."""
    _names.set(None)
    if not is_hosted(backend):
        return
    _names.set(())
    if not patient_id:
        return
    if chunk_repo is None:
        from app.repositories.chunks import ChunkRepository

        chunk_repo = ChunkRepository()
    rows = await chunk_repo.get_by_patient_id(patient_id, org_id, source_type="EMR", limit=_CHART_ROWS)
    _names.set(collect_identifiers(*(str(row.get("text") or row.get("content") or "") for row in rows)))


def remember(*texts: str) -> None:
    """A name shown anywhere in this request's patient text, earlier turns included, is kept out of all of it."""
    names = _names.get()
    if names is None:
        return
    found = {*names, *collect_identifiers(*texts)}
    _names.set(tuple(sorted(found, key=lambda item: (-len(item), item))))


class PublicText(str):
    """Published evidence. The chart rules would remove its dates, sites and author names."""


def patient_text_for_model(text: str) -> str:
    """The question or chart text as the model may see it."""
    names = _names.get()
    return text if names is None or isinstance(text, PublicText) else deidentify_patient_text(text, names)


def document_texts_for_embedding(rows: List[Dict[str, Any]]) -> List[str]:
    """Stored chunk texts as a hosted embedder may see them: chart rows are de-identified first."""
    texts = [str(row.get("text") or row.get("content") or "") for row in rows]
    if not settings.CLOUD_MODE:
        return texts
    charted = [str(getattr(row.get("source_type"), "value", row.get("source_type"))).upper() == "EMR" for row in rows]
    names = collect_identifiers(*(text for text, emr in zip(texts, charted) if emr))
    return [deidentify_patient_text(text, names) if emr else text for text, emr in zip(texts, charted)]


def chart_row_for_model(text: str) -> str:
    """One chart row. A stop date decides whether a stopped medicine still interacts, so a medicine
    that only its removed date kept relevant is named again without the date."""
    cleaned = patient_text_for_model(text)
    if cleaned == text:
        return text
    kept = set(find_drugs(cleaned))
    lost = [drug for drug in find_drugs(text) if drug not in kept]
    return f"Recent medicines that may still interact: {', '.join(lost)}. {cleaned}" if lost else cleaned


def passage_for_model(passage: Any) -> str:
    """An evidence passage. Only chart passages get the strict rules: on literature they would remove
    author names, trial sites and publication dates."""
    source = getattr(passage, "source_type", "")
    text = getattr(passage, "text", "") or ""
    if str(getattr(source, "value", source)).upper() == "EMR":
        text = patient_text_for_model(text)
    return redact_phi_text(text)


def question_for_decider(question: str) -> str:
    """The yes/no decider is hosted even when the answer is written locally, so this is always strict."""
    return deidentify_patient_text(question, _names.get() or ())


def last_check(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Remove the chart's names from everything but the system prompt, in case a prompt builder missed one."""
    names = _names.get()
    if not names:
        return messages
    return [
        {**message, "content": remove_known_names(message["content"], names)}
        if message.get("role") != "system" and isinstance(message.get("content"), str)
        else message
        for message in messages
    ]
