"""Admission control for model-backed routes (API audit F-08).

The local 7B generates one reply at a time, so requests beyond a few queue for minutes, outlive the
caller and then end in a deadline abstention after spending GPU time. A full pool answers 429 with
Retry-After at once instead. The counter needs no lock: the check and the increment run without an
await between them, so no other request can interleave on the event loop.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import AsyncIterator, Callable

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

__all__ = ["AdmissionPool", "chat_pool", "differential_pool"]
