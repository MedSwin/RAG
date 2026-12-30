"""Which patient identifiers one request must keep out of its hosted model calls (ADR 0007).

Each pipeline calls ``start`` once per request. When generation is hosted, it reads the names in the
patient's chart; the prompt builders then pass patient text through the functions below. When every
model runs on this machine nothing is recorded and the text keeps its dates and places.

The names live in a context variable, so concurrent requests never see each other's. They are
identifiers: never log, trace or return them.
"""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any, Dict, Iterable, List, Optional, Tuple

from app.core.config import settings
from app.safety.deidentify import collect_identifiers, deidentify_patient_text, redact_phi_text, remove_known_names
from app.safety.drug_rules import find_drugs

_LOCAL_BACKENDS = {"medswin_local", "local_http"}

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
    # Every chart row, not the newest few: a labelled name can sit on the oldest row. Only the text is read.
    rows = await chunk_repo.get_by_patient_id(
        patient_id, org_id, source_type="EMR", fields=("text", "content"), limit=None
    )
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


def is_patient_linked(source_type: Any, patient_id: Optional[str]) -> bool:
    """A chart row, or any passage that carries a patient: both get the strict rules."""
    return str(getattr(source_type, "value", source_type)).upper() == "EMR" or bool(patient_id)


def reranker_text(passage: Any) -> Any:
    """What the hosted reranker may receive for one candidate. Only unlinked literature is published text."""
    text = getattr(passage, "text", "") or ""
    if is_patient_linked(getattr(passage, "source_type", ""), getattr(passage, "patient_id", None)):
        return text
    return PublicText(text)


def chart_names_by_patient(rows: Iterable[Dict[str, Any]]) -> Dict[str, Tuple[str, ...]]:
    """The names on every chart row, grouped by patient. Collect over all batches before embedding."""
    grouped: Dict[str, List[str]] = {}
    for row in rows:
        if str(getattr(row.get("source_type"), "value", row.get("source_type"))).upper() != "EMR":
            continue
        patient = str(row.get("patient_id") or "")
        grouped.setdefault(patient, []).append(str(row.get("text") or row.get("content") or ""))
    return {patient: collect_identifiers(*texts) for patient, texts in grouped.items()}


async def chart_names_for_batch(coll: Any, batch: List[Dict[str, Any]]) -> Dict[str, Tuple[str, ...]]:
    """Names per patient from every stored chart row of the patients in this batch, and the batch itself.

    A name can sit on a chunk outside the batch being embedded, so the batch alone is not enough.
    A batch may span organisations, so the stored rows are read per organisation."""
    wanted: Dict[str, set] = {}
    for row in batch:
        source = str(getattr(row.get("source_type"), "value", row.get("source_type"))).upper()
        if source == "EMR" and str(row.get("patient_id") or ""):
            wanted.setdefault(str(row.get("org_id") or ""), set()).add(str(row.get("patient_id")))
    stored: List[Dict[str, Any]] = []
    for org_id, patients in sorted(wanted.items()):
        stored += await coll.find(
            {"org_id": org_id, "source_type": "EMR", "patient_id": {"$in": sorted(patients)}},
            {"text": 1, "content": 1, "patient_id": 1, "source_type": 1},
        ).to_list(length=None)
    return chart_names_by_patient([*stored, *batch])


def document_texts_for_embedding(
    rows: List[Dict[str, Any]], names_by_patient: Optional[Dict[str, Tuple[str, ...]]] = None
) -> List[str]:
    """Stored chunk texts as a hosted embedder may see them: chart rows are de-identified first.

    ``names_by_patient`` must come from ``chart_names_by_patient`` over every batch of the same
    patients. Without it the names are taken from this batch alone, which misses a name that
    sits on a chunk in another batch."""
    texts = [str(row.get("text") or row.get("content") or "") for row in rows]
    if not settings.CLOUD_MODE:
        return texts
    if names_by_patient is None:
        names_by_patient = chart_names_by_patient(rows)
    out: List[str] = []
    for row, text in zip(rows, texts):
        if str(getattr(row.get("source_type"), "value", row.get("source_type"))).upper() == "EMR":
            names = names_by_patient.get(str(row.get("patient_id") or ""), ())
            out.append(deidentify_patient_text(text, names))
        else:
            out.append(text)
    return out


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
    if is_patient_linked(source, getattr(passage, "patient_id", None)):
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
