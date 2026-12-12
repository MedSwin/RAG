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
