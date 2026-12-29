"""In-memory chat runs that a clinician can reattach to after a reload."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import AsyncIterator, Dict, List, Optional


@dataclass
class ChatRun:
    run_id: str
    user_id: str
    org_id: str
    pipeline: str
    events: List[str] = field(default_factory=list)
    done: bool = False
    cancelled: bool = False
    task: Optional[asyncio.Task] = None
    changed: asyncio.Event = field(default_factory=asyncio.Event)

    def owns(self, user_id: str, org_id: str) -> bool:
        return self.user_id == user_id and self.org_id == org_id

    def append(self, event: str) -> None:
        self.events.append(event)
        self.changed.set()

    def finish(self) -> None:
        self.done = True
        self.changed.set()


_runs: Dict[str, ChatRun] = {}


def get_run(run_id: str) -> Optional[ChatRun]:
    return _runs.get(run_id)


def start_run(run_id: str, user_id: str, org_id: str, pipeline: str) -> ChatRun:
    existing = _runs.get(run_id)
    if existing and existing.owns(user_id, org_id) and existing.pipeline == pipeline:
        return existing
    run = ChatRun(run_id=run_id, user_id=user_id, org_id=org_id, pipeline=pipeline)
    _runs[run_id] = run
    return run


def cancel_run(run_id: str, user_id: str, org_id: str) -> bool:
    run = _runs.get(run_id)
    if not run or not run.owns(user_id, org_id):
        return False
    run.cancelled = True
    if run.task and not run.task.done():
        run.task.cancel()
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
