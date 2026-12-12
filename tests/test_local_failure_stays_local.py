import asyncio

import pytest

from app.core.config import settings
from app.services.adapters import llm as llm_mod


def test_a_dead_local_server_raises_and_never_reaches_another_backend(monkeypatch):
    """Decision of 10 December 2026: no cloud fallback when the local model is down."""
    monkeypatch.setenv("GENERATION_BACKEND", "medswin_local")
    monkeypatch.setenv("MEDSWIN_LLM_URL", "http://127.0.0.1:9/v1/chat/completions")
    monkeypatch.setattr(settings, "GENERATION_BACKEND", "medswin_local", raising=False)
    touched = []
    monkeypatch.setattr(llm_mod.LLMClient, "_call_bedrock", lambda *a, **k: touched.append("bedrock"), raising=False)
    client = llm_mod.LLMClient(base_url="http://unused")
    assert client.backend == "medswin_local"
    with pytest.raises(Exception):
        asyncio.run(client.call_llm([{"role": "user", "content": "hello"}], max_tokens=8))
    assert touched == []
    assert "127.0.0.1" in client.base_url


def test_the_local_model_gets_a_timeout_that_covers_a_queued_answer(monkeypatch):
    monkeypatch.setenv("GENERATION_BACKEND", "medswin_local")
    monkeypatch.setattr(settings, "GENERATION_BACKEND", "medswin_local", raising=False)
    client = llm_mod.LLMClient(base_url="http://unused")
    assert client.timeout >= 180 > settings.LLM_TIMEOUT_S


def test_hosted_models_are_refused_unless_allowed(monkeypatch):
    import pytest

    from app.core.config import settings
    from app.services.adapters.llm import LLMClient

    monkeypatch.setattr(settings, "ALLOW_HOSTED_MODELS", False)
    monkeypatch.setattr(settings, "GENERATION_BACKEND", None)
    monkeypatch.delenv("GENERATION_BACKEND", raising=False)
    monkeypatch.setattr(settings, "CLOUD_MODE", True)
    with pytest.raises(RuntimeError, match="ADR 0001"):
        LLMClient("")
    monkeypatch.setattr(settings, "CLOUD_MODE", False)
    monkeypatch.setattr(settings, "GENERATION_BACKEND", "medswin_local")
    assert LLMClient("").backend == "medswin_local"
