"""Hosted embedding must not receive patient identifiers (ADR 0007)."""

import json

import httpx
import pytest

from app.core.config import settings
from app.safety import patient_text
from app.services.adapters.embedding import EmbeddingClient

CHART = (
    "Name: Margaret Okonkwo-Hale    DOB: 04/07/1959    MRN: 4821973\n"
    "Address: 27 Wattle Grove, Ballarat VIC 3350\n"
    "67-year-old female. Takes warfarin 5 mg daily."
)


class Charts:
    async def get_by_patient_id(self, patient_id, org_id, limit=None, **_kwargs):
        return [{"source_type": "EMR", "text": CHART}]


@pytest.mark.asyncio
async def test_hosted_embedding_does_not_send_the_patient_name(monkeypatch):
    monkeypatch.setattr(settings, "CLOUD_MODE", True)
    monkeypatch.setattr(settings, "ALLOW_HOSTED_MODELS", True)
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        dim = settings.active_embedding_dimension()
        return httpx.Response(200, json={"data": [{"embedding": [0.1] * dim, "index": 0}]})

    await patient_text.start("openai_compat", "pt-1", "org", Charts())
    client = EmbeddingClient("https://embed.test/embeddings")
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client.protocol = "foundry_models"
    try:
        await client.embed(["Can Margaret take ibuprofen with warfarin?"], input_type="query")
    finally:
        await client.client.aclose()

    sent = json.dumps(bodies)
    assert "Margaret" not in sent
    assert "ibuprofen" in sent.lower()


@pytest.mark.asyncio
async def test_local_embedding_keeps_the_patient_name_on_this_machine(monkeypatch):
    monkeypatch.setattr(settings, "CLOUD_MODE", False)
    seen = []

    class Local(EmbeddingClient):
        def _wants_inprocess_local(self):
            return True

        async def _local_embed(self, texts):
            seen.extend(texts)
            return [[0.1, 0.2] for _ in texts]

    await patient_text.start("medswin_local", "pt-1", "org", Charts())
    client = Local("local://medembed")
    await client.embed(["Can Margaret take ibuprofen with warfarin?"])
    assert any("Margaret" in text for text in seen)


@pytest.mark.asyncio
async def test_hosted_rerank_does_not_send_the_patient_name(monkeypatch):
    from app.services.adapters.reranker import RerankerClient

    monkeypatch.setattr(settings, "CLOUD_MODE", True)
    monkeypatch.setattr(settings, "ALLOW_HOSTED_MODELS", True)
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.9}]})

    await patient_text.start("openai_compat", "pt-1", "org", Charts())
    client = RerankerClient("https://rerank.test/rerank")
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client.provider = "cohere"
    try:
        await client.rerank(
            "Can Margaret take ibuprofen with warfarin?",
            ["Warfarin interacts with ibuprofen."],
        )
    finally:
        await client.client.aclose()

    sent = json.dumps(bodies)
    assert "Margaret" not in sent
    assert "ibuprofen" in sent.lower()


@pytest.mark.asyncio
async def test_hosted_rerank_does_not_send_a_chart_passage_name(monkeypatch):
    from app.services.adapters.reranker import RerankerClient

    monkeypatch.setattr(settings, "CLOUD_MODE", True)
    monkeypatch.setattr(settings, "ALLOW_HOSTED_MODELS", True)
    bodies = []

    def handler(request):
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.9}]})

    await patient_text.start("openai_compat", "pt-1", "org", Charts())
    client = RerankerClient("https://rerank.test/rerank")
    client.client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    client.provider = "cohere"
    try:
        await client.rerank(
            "Can this patient take ibuprofen with warfarin?",
            [CHART],
        )
    finally:
        await client.client.aclose()

    sent = json.dumps(bodies)
    assert "Margaret" not in sent
    assert "warfarin" in sent.lower()


@pytest.mark.asyncio
async def test_hosted_embed_route_deidentifies_without_a_prior_chat_start(monkeypatch):
    from fastapi.testclient import TestClient

    from app.main import app
    from app.safety import patient_text as patient_text_mod

    monkeypatch.setattr(settings, "CLOUD_MODE", True)
    monkeypatch.setattr(settings, "ALLOW_HOSTED_MODELS", True)
    patient_text_mod._names.set(None)
    seen = []

    async def fake_embed(self, texts, input_type=None, request_id=None):
        from app.safety.patient_text import patient_text_for_model

        seen.extend(patient_text_for_model(text) for text in texts)
        dim = settings.active_embedding_dimension()
        import numpy as np

        return [np.full(dim, 0.1, dtype=np.float32) for _ in texts]

    monkeypatch.setattr(EmbeddingClient, "embed", fake_embed)
    resp = TestClient(app).post(
        "/api/v1/embedding/embed",
        json={"text": "Name: Margaret Okonkwo-Hale. Can she take ibuprofen with warfarin?", "input_type": "query"},
    )
    assert resp.status_code == 200
    assert seen
    assert "Margaret" not in seen[0]
    assert "ibuprofen" in seen[0].lower()
