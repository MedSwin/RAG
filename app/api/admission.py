"""Admission control for model-backed routes (API audit F-08).

The local 7B generates one reply at a time, so requests beyond a few queue for minutes, outlive the
caller and then end in a deadline abstention after spending GPU time. A full pool answers 429 with
Retry-After at once instead. The counter needs no lock: the check and the increment run without an
await between them, so no other request can interleave on the event loop.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from typing import AsyncIterator, Callable, Deque, Dict

from fastapi import HTTPException

from app.core import telemetry


class AdmissionPool:
    def __init__(self, name: str, limit: Callable[[], int], retry_after_s: int, busy_detail: str) -> None:
        self.name = name
        self._limit = limit
        self.retry_after_s = retry_after_s
        self.busy_detail = busy_detail
        self.in_use = 0

    @property
    def limit(self) -> int:
        return max(1, int(self._limit()))

    @asynccontextmanager
    async def slot(self, route: str) -> AsyncIterator[None]:
        if self.in_use >= self.limit:
            telemetry.record(route, "refused", "busy", 0.0)
            raise HTTPException(
                status_code=429,
                detail=self.busy_detail,
                headers={"Retry-After": str(self.retry_after_s)},
            )
        self.in_use += 1
        try:
            yield
        finally:
            self.in_use -= 1


def _chat_limit() -> int:
    from app.core.config import settings

    return settings.CHAT_MAX_CONCURRENCY


def _differential_limit() -> int:
    from app.core.config import settings

    return settings.DIFFERENTIAL_MAX_CONCURRENCY


# Chat, compare and CDS Hooks evidence calls share one pool: they share the one generator.
chat_pool = AdmissionPool(
    "chat", _chat_limit, retry_after_s=60, busy_detail="MedSwin is answering other questions. Retry in a minute."
)
# A differential costs about eight model calls.
differential_pool = AdmissionPool(
    "differential",
    _differential_limit,
    retry_after_s=30,
    busy_detail="Too many differentials are running. Retry shortly.",
)


class CallerQuota:
    """Per-caller sliding window. A full window answers 429 with Retry-After."""

    def __init__(self) -> None:
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)

    def reset(self) -> None:
        self._hits.clear()

    def check(self, caller: str, route: str, cost: int = 1) -> None:
        """Admit a call that costs `cost` ticks, all or nothing, so a refused call is not charged."""
        from app.core.config import settings

        limit = int(settings.CHAT_PER_CALLER_PER_MINUTE or 0)
        if limit <= 0:
            return
        now = time.monotonic()
        hits = self._hits[caller or "anonymous"]
        while hits and now - hits[0] >= 60:
            hits.popleft()
        if len(hits) + cost > limit:
            wait = 60 - (now - hits[0]) if hits else 60
            retry_after = max(1, int(wait))
            telemetry.record(route, "refused", "quota", 0.0)
            raise HTTPException(
                status_code=429,
                detail="This caller has asked too many questions. Retry shortly.",
                headers={"Retry-After": str(retry_after)},
            )
        hits.extend([now] * cost)


caller_quota = CallerQuota()

__all__ = ["AdmissionPool", "CallerQuota", "caller_quota", "chat_pool", "differential_pool"]
