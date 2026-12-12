import asyncio
import inspect
import json

import pytest

from app.api.v1.endpoints.embedding import get_embedding_info
from app.core.config import Settings, settings
from app.models.medswin import CandidatePassage, EvidenceBundle, SourceType
from app.services.adapters.embedding import EmbeddingClient
from app.services.adapters.llm import LLMClient
from app.services.adapters.reranker import RerankerClient, _cohere_auth_headers
from app.services.medswin.orchestrator import MedSwinOrchestrator
from app.services.storage import StorageService
from app.services.prompts import answer, emr, guideline, query, safety


@pytest.fixture(autouse=True)
def _hosted_models_allowed(monkeypatch):
    # These tests exercise the hosted adapters on purpose; production refuses them (ADR 0001).
    from app.core.config import settings

    monkeypatch.setattr(settings, "ALLOW_HOSTED_MODELS", True)


class FakeResponse:
    def __init__(self, payload, status_code=200, headers=None):
        self.payload = payload
        self.status_code = status_code
        self.headers = headers or {}

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")
        return None

    def json(self):
        return self.payload


@pytest.mark.asyncio
async def test_llm_client_injects_schema_once_and_uses_cloud_headers(monkeypatch):
    seen = {}
    monkeypatch.setattr(settings, "CLOUD_PROVIDER", "foundry")
    monkeypatch.setenv("GENERATION_BACKEND", "foundry")
    client = LLMClient("https://example.test/openai/v1/chat/completions", model="gpt-5.4", api_key="key")

    async def fake_post(url, json, headers):
        seen["url"] = url
        seen["json"] = json
        seen["headers"] = headers
        return FakeResponse({"choices": [{"message": {"content": "{\"ok\": true}"}}]})

    client.client.post = fake_post

    response = await client.call_llm(
        [{"role": "system", "content": query.SYSTEM}, {"role": "user", "content": "q"}],
        json_schema=query.SCHEMA,
        max_tokens=32,
    )

    assert response["content"] == "{\"ok\": true}"
    assert seen["json"]["model"] == "gpt-5.4"
    assert "max_tokens" not in seen["json"]
    assert seen["json"]["max_completion_tokens"] == 32
    assert "temperature" not in seen["json"]
    assert seen["headers"]["api-key"] == "key"
    schema_messages = [
        item for item in seen["json"]["messages"]
        if "Return valid JSON matching this schema" in item["content"]
    ]
    assert len(schema_messages) == 1


@pytest.mark.asyncio
async def test_cloud_embedding_payload_uses_deployment_model_and_api_key(monkeypatch):
    # Local/non-cloud compatibility path remains OpenAI-shaped when cloud mode
    # is not enabled for the process.
    monkeypatch.setattr(settings, "CLOUD_MODE", False)
    seen = {}
    client = EmbeddingClient("https://example.test/openai/v1/embeddings", model="embed-v-4-0", api_key="key")

    async def fake_post(url, json, headers):
        seen["json"] = json
        seen["headers"] = headers
        return FakeResponse({"data": [{"embedding": [0.1, 0.2, 0.3]}]})

    client.client.post = fake_post
    embeddings = await client.embed(["sample"])

    assert seen["json"] == {"input": ["sample"], "model": "embed-v-4-0"}
    assert seen["headers"]["api-key"] == "key"
    assert embeddings[0].tolist() == pytest.approx([0.1, 0.2, 0.3])


@pytest.mark.asyncio
async def test_foundry_embedding_payload_preserves_document_intent(monkeypatch):
    seen = {}
    monkeypatch.setattr(settings, "CLOUD_MODE", True)
    monkeypatch.setattr(settings, "CLOUD_PROVIDER", "foundry")
    monkeypatch.setattr(settings, "CLOUD_EMBEDDING", "embed-v-4-0")
    monkeypatch.setattr(settings, "CLOUD_EMBEDDING_DIMENSION", 3)
    monkeypatch.setattr(settings, "CLOUD_EMBEDDING_URI", "https://example.test/models/embeddings?api-version=2024-05-01-preview")

    client = EmbeddingClient("ignored", model="embed-v-4-0", api_key="key")

    async def fake_post(url, json, headers):
        seen["url"] = url
        seen["json"] = json
        seen["headers"] = headers
        return FakeResponse({"data": [{"embedding": [0.1, 0.2, 0.3]}]})

    client.client.post = fake_post
    embeddings = await client.embed(["document text"], input_type="document")

    assert seen["url"].startswith("https://example.test/models/embeddings")
    assert seen["json"]["model"] == "embed-v-4-0"
    assert seen["json"]["input_type"] == "document"
    assert seen["json"]["dimensions"] == 3
    assert seen["headers"]["api-key"] == "key"
    assert embeddings[0].tolist() == pytest.approx([0.1, 0.2, 0.3])


@pytest.mark.asyncio
async def test_embedding_client_retries_after_rate_limit_cooldown(monkeypatch):
    calls = 0
    monkeypatch.setattr(settings, "CLOUD_MODE", False)
    monkeypatch.setattr(settings, "MODEL_RATE_LIMIT_BASE_COOLDOWN_S", 0.0)
    monkeypatch.setattr(settings, "MODEL_RATE_LIMIT_MAX_COOLDOWN_S", 0.0)
    monkeypatch.setattr(settings, "MODEL_RATE_LIMIT_JITTER_S", 0.0)

    client = EmbeddingClient("https://example.test/openai/v1/embeddings", model="embed-v-4-0", api_key="key")

    async def fake_post(url, json, headers):
        nonlocal calls
        calls += 1
        if calls == 1:
            return FakeResponse({"error": "rate limited"}, status_code=429, headers={"Retry-After": "0"})
        return FakeResponse({"data": [{"embedding": [0.4, 0.5]}]})

    client.client.post = fake_post
    embeddings = await client.embed(["sample"])

    assert calls == 2
    assert embeddings[0].tolist() == pytest.approx([0.4, 0.5])


@pytest.mark.asyncio
async def test_cohere_reranker_response_maps_relevance_scores(monkeypatch):
    seen = {}
    monkeypatch.delenv("CLOUD_RERANKER_AUTH_SCHEME", raising=False)
    client = RerankerClient(
        "https://example.test/providers/cohere/v2/rerank",
        model="Cohere-rerank-v4.0-fast",
        api_key="key",
        provider="cohere",
    )

    async def fake_post(url, json, headers):
        seen["json"] = json
        seen["headers"] = headers
        return FakeResponse({"results": [{"index": 1, "relevance_score": 0.91}, {"index": 0, "relevance_score": 0.42}]})

    client.client.post = fake_post
    results = await client.rerank("query", ["a", "b"])

    assert seen["json"]["model"] == "Cohere-rerank-v4.0-fast"
    assert seen["json"]["documents"] == ["a", "b"]
    assert seen["headers"]["Authorization"] == "Bearer key"
    assert results[0]["index"] == 1
    assert results[0]["p_hat"] == 0.91
    assert results[0]["calibration_version"] == "identity:cohere-v2"


def test_cohere_reranker_auth_scheme_is_explicitly_configurable(monkeypatch):
    monkeypatch.setenv("CLOUD_RERANKER_AUTH_SCHEME", "api-key")
    assert _cohere_auth_headers("secret") == {"api-key": "secret"}
    monkeypatch.setenv("CLOUD_RERANKER_AUTH_SCHEME", "raw")
    assert _cohere_auth_headers("secret") == {"Authorization": "secret"}


def test_prompt_modules_have_direct_system_prompts_and_schemas():
    for module in [answer, emr, guideline, query, safety]:
        assert module.SYSTEM.strip()
        assert "Return JSON only" in module.SYSTEM
        assert module.SCHEMA["type"] == "object"


def test_orchestrator_no_longer_contains_inline_you_are_prompts():
    source = inspect.getsource(MedSwinOrchestrator)
    assert "You are a " not in source
    assert "json_schema={" not in source


def test_settings_accept_azure_and_cloud_defaults_without_env_file(monkeypatch):
    # Ignore process/.env cloud profile so this asserts constructor defaults only.
    for key in (
        "CLOUD_MODE",
        "CLOUD_PROVIDER",
        "CLOUD_MODEL",
        "FOUNDRY_MODEL",
        "CLOUD_EMBEDDING",
        "CLOUD_RERANKER",
        "CLOUD_EMBEDDING_URI",
        "CLOUD_RERANKER_URI",
        "AZURE_AI_FOUNDRY_ENDPOINT",
        "AZURE_AI_FOUNDRY_API_KEY",
    ):
        monkeypatch.delenv(key, raising=False)

    config = Settings(
        _env_file=None,
        AZURE_AI_FOUNDRY_ENDPOINT="https://example.services.ai.azure.com",
        AZURE_AI_FOUNDRY_API_KEY="secret",
    )

    assert config.CLOUD_MODE is False
    assert config.CLOUD_PROVIDER == "bedrock"
    assert config.BEDROCK_CHAT_MODEL == "global.openai.gpt-6-luna"
    assert config.BEDROCK_EMBED_MODEL == "global.cohere.embed-v4:0"
    assert config.BEDROCK_RERANK_MODEL == "cohere.rerank-v3-5:0"
    assert config.CLOUD_MODEL == "gpt-5.4"
    assert config.CLOUD_EMBEDDING == "embed-v-4-0"
    foundry = Settings(
        _env_file=None,
        CLOUD_PROVIDER="foundry",
        AZURE_AI_FOUNDRY_ENDPOINT="https://example.services.ai.azure.com",
        AZURE_AI_FOUNDRY_API_KEY="secret",
    )
    assert foundry.cloud_chat_url() == "https://example.services.ai.azure.com/openai/v1/chat/completions"
    assert foundry.cloud_embedding_url().startswith("https://example.services.ai.azure.com/models/embeddings")
    assert foundry.cloud_reranker_url() == "https://example.services.ai.azure.com/providers/cohere/v2/rerank"


def test_storage_filters_stale_cloud_embedding_space(monkeypatch):
    monkeypatch.setattr(settings, "CLOUD_MODE", True)
    monkeypatch.setattr(settings, "CLOUD_PROVIDER", "foundry")
    monkeypatch.setattr(settings, "CLOUD_EMBEDDING", "embed-v-4-0")
    monkeypatch.setattr(settings, "CLOUD_EMBEDDING_DIMENSION", 1536)

    service = StorageService()
    stale = service._stale_embedding_filter(org_id="bench-org")
    active = service._index_embedding_filter()

    assert {"embedding_space": {"$ne": "cloud:embed-v-4-0"}} in stale["$or"]
    assert {"embedding_dim": {"$ne": 1536}} in stale["$or"]
    assert active["embedding_model"] == "embed-v-4-0"
    assert active["embedding_space"] == "cloud:embed-v-4-0"
    assert active["embedding_dim"] == 1536
    assert stale["org_id"] == "bench-org"


def test_bedrock_index_filter_uses_the_active_embedder_not_the_azure_alias(monkeypatch):
    monkeypatch.setattr(settings, "CLOUD_MODE", True)
    monkeypatch.setattr(settings, "CLOUD_PROVIDER", "bedrock")
    monkeypatch.setattr(settings, "CLOUD_EMBEDDING", "embed-v-4-0")
    monkeypatch.setattr(settings, "BEDROCK_EMBED_MODEL", "global.cohere.embed-v4:0")
    monkeypatch.setattr(settings, "BEDROCK_EMBED_DIMENSION", 1536)

    active = StorageService()._index_embedding_filter()
    from app.retrieval.filters import retrieval_filter

    query_filter = retrieval_filter("org-1", None, None, {})
    assert active["embedding_model"] == "global.cohere.embed-v4:0"
    assert active["embedding_space"] == "cloud:global.cohere.embed-v4:0"
    assert query_filter["embedding_model"] == "global.cohere.embed-v4:0"
    assert query_filter["embedding_space"] == "cloud:global.cohere.embed-v4:0"


def test_final_answer_renderer_rejects_fabricated_citations():
    orchestrator = MedSwinOrchestrator(embedding_client=None, reranker_client=None)
    bundle = EvidenceBundle(
        passages=[
            CandidatePassage(
                chunk_id="real",
                doc_id="d1",
                source_type=SourceType.CPG,
                text="Guideline text.",
            )
        ],
        total_tokens=10,
        cpg_count=1,
        emr_count=0,
        lit_count=0,
    )

    rendered = orchestrator._render_final_answer(
        {
            "answer": "Evidence supports clinician review.",
            "evidence_used": [{"chunk_id": "fake", "use": "not real"}, {"chunk_id": "real", "use": "guideline"}],
            "uncertainty": "Low for the cited guideline only.",
            "contraindications_risks": [],
            "next_steps": [],
            "insufficient_evidence": False,
        },
        bundle,
    )

    assert "real: guideline" in rendered
    assert "fake" not in rendered


def test_embedding_info_names_the_active_cloud_provider(monkeypatch):
    monkeypatch.setattr(settings, "CLOUD_MODE", True)
    monkeypatch.setattr(settings, "CLOUD_PROVIDER", "bedrock")
    monkeypatch.setattr(settings, "AWS_BEDROCK_REGION", "ap-southeast-2")
    monkeypatch.setattr(settings, "BEDROCK_EMBED_MODEL", "global.cohere.embed-v4:0")
    monkeypatch.setattr(settings, "BEDROCK_EMBED_DIMENSION", 1536)
    bedrock = asyncio.run(get_embedding_info())
    assert bedrock["device"] == "bedrock"
    assert bedrock["model_path"] == "bedrock://ap-southeast-2"
    assert bedrock["model_name"] == "global.cohere.embed-v4:0"
    assert bedrock["dimension"] == 1536

    monkeypatch.setattr(settings, "CLOUD_PROVIDER", "foundry")
    monkeypatch.setattr(settings, "AZURE_AI_FOUNDRY_ENDPOINT", "https://example.services.ai.azure.com")
    monkeypatch.setattr(settings, "CLOUD_EMBEDDING", "embed-v-4-0")
    foundry = asyncio.run(get_embedding_info())
    assert foundry["device"] == "azure-foundry"
    assert foundry["model_path"].startswith("https://example.services.ai.azure.com/")
