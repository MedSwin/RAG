"""Agentic audit M4: the trace records how the answer's model call ended."""

import asyncio
import logging

import httpx

from app.core.config import settings
from app.services.adapters import llm as llm_mod

SCHEMA = {"type": "object", "properties": {"answer": {"type": "string"}, "stance": {"type": "string"}}}


def _client(monkeypatch, handler):
    monkeypatch.setenv("GENERATION_BACKEND", "medswin_local")
    monkeypatch.setattr(settings, "GENERATION_BACKEND", "medswin_local", raising=False)
    client = llm_mod.LLMClient(base_url="http://unused")
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return client


def _reply(**extra):
    return {
        "choices": [{"message": {"content": '{"answer": "x"}'}, "finish_reason": extra.pop("finish", "stop")}],
        "usage": {"total_tokens": 3},
        **extra,
    }


def test_the_local_reply_carries_its_stop_reason_and_schema_flag(monkeypatch):
    client = _client(monkeypatch, lambda req: httpx.Response(200, json=_reply(finish="length", schema_constrained=False)))
    out = asyncio.run(client.call_llm([{"role": "user", "content": "q"}], json_schema=SCHEMA, max_tokens=8))
    assert out["generation"] == {"finish_reason": "length", "schema_constrained": False, "response_format_dropped": False}


def test_a_400_retry_without_the_schema_is_logged_and_recorded(monkeypatch, caplog):
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(400, json={"error": "response_format not supported"})
        return httpx.Response(200, json=_reply())

    client = _client(monkeypatch, handler)
    with caplog.at_level(logging.WARNING):
        out = asyncio.run(client.call_llm([{"role": "user", "content": "q"}], json_schema=SCHEMA, max_tokens=8))
    assert len(calls) == 2
    assert out["generation"]["response_format_dropped"] is True
    assert out["generation"]["schema_constrained"] is False
    assert any("refused response_format" in r.getMessage() for r in caplog.records)


