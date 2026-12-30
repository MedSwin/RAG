"""REL-01: a hosted 429 cooldown longer than the generation cap fails fast instead of holding a chat slot."""

import asyncio
import logging
import time

import httpx
import pytest

from app.services.adapters.rate_limit import AdaptiveModelRateLimiter, RateLimitCooldownExceeded

LOG = logging.getLogger("test.cooldown")


def _client(handler):
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_a_429_whose_cooldown_exceeds_the_cap_fails_at_once_for_generation():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(429, headers={"Retry-After": "600"})

    async def scenario():
        limiter = AdaptiveModelRateLimiter()
        async with _client(handler) as client:
            with pytest.raises(RateLimitCooldownExceeded):
                await asyncio.wait_for(
                    limiter.post(
                        client, "https://gateway.test/v1/chat", key="deployment-a", logger=LOG,
                        json={}, headers={}, max_cooldown_wait_s=30.0,
                    ),
                    5,
                )

    started = time.monotonic()
    asyncio.run(scenario())
    assert len(calls) == 1
    assert time.monotonic() - started < 5


def test_a_cooldown_already_longer_than_the_cap_is_not_waited_out():
    calls = []

    def handler(request):
        calls.append(request)
        return httpx.Response(200, json={"ok": True})

    async def scenario():
        limiter = AdaptiveModelRateLimiter()
        limiter._cooldown_until = time.monotonic() + 600
        async with _client(handler) as client:
            with pytest.raises(RateLimitCooldownExceeded):
                await asyncio.wait_for(
                    limiter.post(
                        client, "https://gateway.test/v1/chat", key="deployment-b", logger=LOG,
                        json={}, headers={}, max_cooldown_wait_s=30.0,
                    ),
                    5,
                )

    asyncio.run(scenario())
    assert calls == []


def test_a_short_cooldown_is_still_waited_out_and_retried():
    responses = iter([httpx.Response(429, headers={"Retry-After": "0.05"}), httpx.Response(200, json={"ok": True})])

    def handler(request):
        return next(responses)

    async def scenario():
        limiter = AdaptiveModelRateLimiter()
        async with _client(handler) as client:
            return await limiter.post(
                client, "https://gateway.test/v1/chat", key="deployment-c", logger=LOG,
                json={}, headers={}, max_cooldown_wait_s=30.0,
            )

    assert asyncio.run(scenario()).status_code == 200
