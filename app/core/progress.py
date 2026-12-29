"""Progress of one request, for the streamed chat route.

The orchestrators report what they are doing without knowing who listens. The streaming route sets a
listener for its own request; every other caller has none, and then each call here does nothing.
The listener lives in a context variable, so two requests on one event loop never hear each other.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Callable, Dict, Iterator, Optional

Listener = Callable[[str, Dict[str, Any]], None]

STAGES = {
    "understanding": "Reading the question",
    "searching": "Searching the evidence",
    "checking_evidence": "Checking the evidence",
    "writing": "Writing the answer",
    "checking_answer": "Checking the answer against the evidence",
}

_listener: ContextVar[Optional[Listener]] = ContextVar("medswin_progress_listener", default=None)
_deltas_sent: ContextVar[bool] = ContextVar("medswin_progress_deltas_sent", default=False)


@contextmanager
def listening(listener: Listener) -> Iterator[None]:
    token = _listener.set(listener)
    sent = _deltas_sent.set(False)
    try:
        yield
    finally:
        _listener.reset(token)
        _deltas_sent.reset(sent)


def active() -> bool:
    return _listener.get() is not None


def status(stage: str) -> None:
    listener = _listener.get()
    if listener is not None:
        listener("status", {"stage": stage, "message": STAGES[stage]})


def delta(text: str) -> None:
    """Send answer text. Only text that has passed the answer checks may be sent."""
    listener = _listener.get()
    if listener is not None and text:
        _deltas_sent.set(True)
        listener("delta", {"text": text})


def deltas_sent() -> bool:
    return _deltas_sent.get()
