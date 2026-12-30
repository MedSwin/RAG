"""OpenAI-compatible gateway contracts (FreeRouter). These tests do not call the network."""

import json

import httpx
import pytest

from app.core.config import settings
from app.services.adapters.llm import LLMClient


@pytest.fixture(autouse=True)
def _hosted_models_allowed(monkeypatch):
    # These tests exercise the hosted adapters on purpose; production refuses them (ADR 0001).
    from app.core.config import settings

    monkeypatch.setattr(settings, "ALLOW_HOSTED_MODELS", True)


def _gateway(monkeypatch, model="google/gemini-3.5-flash"):
    monkeypatch.setenv("GENERATION_BACKEND", "freerouter")
    monkeypatch.setenv("OPENAI_COMPAT_MODEL", model)
    monkeypatch.setattr(settings, "OPENAI_COMPAT_BASE_URL", "https://gateway.test/v1/")
    monkeypatch.setattr(settings, "OPENAI_COMPAT_API_KEY", "sk-test")
    monkeypatch.delenv("OPENAI_COMPAT_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_COMPAT_API_KEY", raising=False)
    monkeypatch.delenv("LLM_DEFAULT_MAX_TOKENS", raising=False)


def _install_transport(client: LLMClient, handler):
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_freerouter_resolves_to_the_openai_compatible_backend(monkeypatch):
    _gateway(monkeypatch)
    assert settings.resolved_generation_backend() == "openai_compat"
    assert settings.openai_compat_chat_url() == "https://gateway.test/v1/chat/completions"
    assert settings.active_generation_model() == "google/gemini-3.5-flash"


def test_hosted_generation_waits_long_enough_for_a_streamed_synthesis(monkeypatch):
    _gateway(monkeypatch)
    client = LLMClient("http://ignored")
    assert client.timeout >= 180


def test_the_gateway_falls_back_to_the_free_router_names(monkeypatch):
    monkeypatch.setattr(settings, "OPENAI_COMPAT_BASE_URL", None)
    monkeypatch.setattr(settings, "OPENAI_COMPAT_API_KEY", None)
    monkeypatch.setattr(settings, "FREE_ROUTER_API_URL", "https://router.test/v1")
    monkeypatch.setattr(settings, "FREE_ROUTER_API_KEY", "sk-fr")
    monkeypatch.delenv("OPENAI_COMPAT_BASE_URL", raising=False)
    monkeypatch.delenv("OPENAI_COMPAT_API_KEY", raising=False)
    assert settings.openai_compat_chat_url() == "https://router.test/v1/chat/completions"
    assert settings.openai_compat_api_key() == "sk-fr"


def test_a_gateway_without_a_key_refuses_to_start(monkeypatch):
    _gateway(monkeypatch)
    monkeypatch.setattr(settings, "OPENAI_COMPAT_API_KEY", None)
    monkeypatch.setattr(settings, "FREE_ROUTER_API_KEY", None)
    with pytest.raises(ValueError):
        LLMClient("http://ignored")


@pytest.mark.asyncio
async def test_the_gateway_sends_a_bearer_key_a_schema_and_an_output_cap(monkeypatch):
    _gateway(monkeypatch)
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["auth"] = request.headers.get("authorization")
        seen["api_key"] = request.headers.get("api-key")
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json={"choices": [{"message": {"content": "{\"answer\": \"ok\"}"}}]})

    client = LLMClient("http://ignored")
    _install_transport(client, handler)
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}, "required": ["answer"]}
    result = await client.call_llm([{"role": "user", "content": "q"}], json_schema=schema, temperature=0.0)
    await client.close()

    assert result["content"] == "{\"answer\": \"ok\"}"
    assert seen["auth"] == "Bearer sk-test"
    assert seen["api_key"] is None
    assert seen["body"]["model"] == "google/gemini-3.5-flash"
    assert seen["body"]["response_format"]["json_schema"]["schema"] == schema
    assert seen["body"]["max_tokens"] == settings.OPENAI_COMPAT_MAX_OUTPUT_TOKENS


@pytest.mark.asyncio
async def test_a_model_that_rejects_response_format_gets_one_plain_retry(monkeypatch):
    _gateway(monkeypatch)
    bodies = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if "response_format" in body:
            return httpx.Response(400, json={"error": "response_format unsupported"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "{\"answer\": \"ok\"}"}}]})

    client = LLMClient("http://ignored")
    _install_transport(client, handler)
    schema = {"type": "object", "properties": {"answer": {"type": "string"}}}
    result = await client.call_llm([{"role": "user", "content": "q"}], json_schema=schema)
    await client.close()

    assert result["content"] == "{\"answer\": \"ok\"}"
    assert len(bodies) == 2
    assert "response_format" not in bodies[1]
    assert any("answer" in str(message.get("content")) for message in bodies[1]["messages"])


@pytest.mark.asyncio
async def test_a_gateway_503_is_retried_once_before_the_answer_is_withheld(monkeypatch):
    _gateway(monkeypatch)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": "unavailable"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "{\"answer\": \"ok\"}"}}]})

    client = LLMClient("http://ignored")
    _install_transport(client, handler)
    result = await client.call_llm([{"role": "user", "content": "q"}])
    await client.close()

    assert result["content"] == "{\"answer\": \"ok\"}"
    assert calls["n"] == 2


@pytest.mark.asyncio
async def test_a_gateway_stream_retries_one_503_before_failing(monkeypatch):
    _gateway(monkeypatch)
    calls = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503, json={"error": "unavailable"})
        payload = (
            'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=payload)

    client = LLMClient("http://ignored")
    _install_transport(client, handler)
    chunks = [chunk async for chunk in client.stream_llm([{"role": "user", "content": "q"}])]
    await client.close()

    assert chunks == ["ok"]
    assert calls["n"] == 2


@pytest.mark.asyncio
async def test_the_gateway_stream_yields_delta_text_in_order(monkeypatch):
    _gateway(monkeypatch)
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        payload = (
            'data: {"choices":[{"delta":{"content":"{\\"answer\\": "}}]}\n\n'
            'data: {"choices":[{"delta":{"content":"\\"ok\\"}"}}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=payload)

    client = LLMClient("http://ignored")
    _install_transport(client, handler)
    chunks = [chunk async for chunk in client.stream_llm([{"role": "user", "content": "q"}])]
    await client.close()

    assert seen["body"]["stream"] is True
    assert chunks == ['{"answer": ', '"ok"}']
    assert "".join(chunks) == '{"answer": "ok"}'


@pytest.mark.asyncio
async def test_an_empty_nonstream_reply_is_filled_from_the_stream(monkeypatch):
    _gateway(monkeypatch)
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(bool(body.get("stream")))
        if body.get("stream"):
            payload = (
                'data: {"choices":[{"delta":{"role":"assistant"}}]}\n\n'
                'data: {"choices":[{"delta":{"content":"pong"},"finish_reason":"stop"}]}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=payload)
        return httpx.Response(200, json={"choices": [{"finish_reason": "length", "message": {"content": None}}]})

    client = LLMClient("http://ignored")
    _install_transport(client, handler)
    result = await client.call_llm([{"role": "user", "content": "q"}])
    await client.close()

    assert result["content"] == "pong"
    assert calls == [False, True]


@pytest.mark.asyncio
async def test_an_empty_reply_is_retried_once_before_it_fails(monkeypatch):
    _gateway(monkeypatch)
    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        streamed = bool(body.get("stream"))
        calls.append(streamed)
        if streamed:
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content="data: [DONE]\n\n")
        if calls.count(False) == 1:
            return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": None}}]})
        return httpx.Response(200, json={"choices": [{"finish_reason": "stop", "message": {"content": "pong"}}]})

    client = LLMClient("http://ignored")
    _install_transport(client, handler)
    result = await client.call_llm([{"role": "user", "content": "q"}])
    await client.close()

    assert result["content"] == "pong"
    assert calls == [False, True, False]


def test_a_streamed_reply_reports_the_finish_reason_it_ended_with(monkeypatch):
    import asyncio

    _gateway(monkeypatch)

    def handler(request: httpx.Request) -> httpx.Response:
        payload = (
            'data: {"choices":[{"delta":{"content":"{\\"answer\\": \\"X"}}]}\n\n'
            'data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n'
            "data: [DONE]\n\n"
        )
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=payload)

    async def run():
        client = LLMClient("http://ignored")
        _install_transport(client, handler)
        info = {}
        _ = [chunk async for chunk in client.stream_llm([{"role": "user", "content": "q"}], info=info)]
        await client.close()
        return info

    assert asyncio.run(run())["finish_reason"] == "length"
