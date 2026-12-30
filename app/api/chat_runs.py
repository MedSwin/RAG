"""In-memory chat runs that a clinician can reattach to after a reload."""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import AsyncIterator, Dict, List, Optional

# A finished run can be reattached for this long, then it leaves memory.
RETENTION_S = 3600.0


class RunIdInUse(Exception):
    """The run id already names another caller's run, or another pipeline's."""


@dataclass
class ChatRun:
    run_id: str
    user_id: str
    org_id: str
    pipeline: str
    # The chart the run reads; a caller must still be allowed to see it when it reattaches.
    patient_id: Optional[str] = None
    # A digest of the question and constraints. A run_id reused with another question is refused (API-03).
    fingerprint: Optional[str] = None
    events: List[str] = field(default_factory=list)
    done: bool = False
    cancelled: bool = False
    task: Optional[asyncio.Task] = None
    finished_at: Optional[float] = None
    changed: asyncio.Event = field(default_factory=asyncio.Event)

    def owns(self, user_id: str, org_id: str) -> bool:
        return self.user_id == user_id and self.org_id == org_id

    def append(self, event: str) -> None:
        self.events.append(event)
        self.changed.set()

    def finish(self) -> None:
        self.done = True
        if self.finished_at is None:
            self.finished_at = time.monotonic()
        self.changed.set()


_runs: Dict[str, ChatRun] = {}


def get_run(run_id: str) -> Optional[ChatRun]:
    # Retention is enforced on read too, so an expired run cannot be reattached between sweeps (API-05).
    _drop_expired()
    return _runs.get(run_id)


def start_run(
    run_id: str,
    user_id: str,
    org_id: str,
    pipeline: str,
    patient_id: Optional[str] = None,
    fingerprint: Optional[str] = None,
) -> ChatRun:
    _drop_expired()
    existing = _runs.get(run_id)
    if existing:
        # Re-sending the same question reattaches. Another question under the same id is refused,
        # so the old answer is never replayed as the answer to a new question.
        same_question = fingerprint is None or existing.fingerprint == fingerprint
        if existing.owns(user_id, org_id) and existing.pipeline == pipeline and existing.patient_id == (patient_id or None) and same_question:
            return existing
        raise RunIdInUse(run_id)
    run = ChatRun(
        run_id=run_id,
        user_id=user_id,
        org_id=org_id,
        pipeline=pipeline,
        patient_id=patient_id or None,
        fingerprint=fingerprint,
    )
    _runs[run_id] = run
    return run


def discard_run(run_id: str) -> None:
    """Forget a run that was refused before it started, so the same id can be sent again."""
    _runs.pop(run_id, None)


def _drop_expired() -> None:
    cutoff = time.monotonic() - RETENTION_S
    for run_id in [key for key, run in _runs.items() if run.finished_at is not None and run.finished_at < cutoff]:
        del _runs[run_id]


def cancel_run(run_id: str, user_id: str, org_id: str) -> bool:
    run = _runs.get(run_id)
    if not run or not run.owns(user_id, org_id):
        return False
    run.cancelled = True
    if run.task and not run.task.done():
        # The task writes the "stopped" event and then finishes the run; finishing it here would let
        # followers leave before that event. The callback covers a task cancelled before it started.
        run.task.add_done_callback(lambda _: run.finish())
        run.task.cancel()
    else:
        run.finish()
    return True


async def follow(run: ChatRun, start: int = 0) -> AsyncIterator[str]:
    index = max(0, start)
    while True:
        while index < len(run.events):
            event = run.events[index]
            index += 1
            yield event
        if run.done:
            return
        run.changed.clear()
        if index < len(run.events) or run.done:
            continue
        try:
            await asyncio.wait_for(run.changed.wait(), 15.0)
        except asyncio.TimeoutError:
            yield ": keep-alive\n\n"
