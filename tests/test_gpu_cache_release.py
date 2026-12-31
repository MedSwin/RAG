"""The embedder and reranker hand cached GPU memory back after each pass.

Every padded shape stays in the MPS allocator otherwise: on the 48 GB Mac the two models held about
10 GB of driver memory for 4 GB of weights under the evaluation's load.
"""
import asyncio
from types import SimpleNamespace

import torch

from app.api.v1.endpoints import embedding as embedding_endpoint
from app.core import gpu, state
from app.services import reranker as reranker_module
from app.services.adapters.embedding import EmbeddingClient


class _Tokenizer:
    def __call__(self, texts, *args, **kwargs):
        rows = len(texts)
        return {"input_ids": torch.ones((rows, 2), dtype=torch.long), "attention_mask": torch.ones((rows, 2), dtype=torch.long)}


def _embed_model(**inputs):
    return SimpleNamespace(last_hidden_state=torch.ones((inputs["input_ids"].shape[0], 2, 4)))


def _count(monkeypatch, module) -> list:
    calls: list = []
    monkeypatch.setattr(module, "release_gpu_cache", lambda: calls.append(1))
    return calls


def test_the_reranker_releases_after_scoring(monkeypatch) -> None:
    calls = _count(monkeypatch, reranker_module)
    scorer = reranker_module.DocumentReranker.__new__(reranker_module.DocumentReranker)
    scorer.model_type, scorer.device, scorer.tokenizer = "bge-m3", "cpu", _Tokenizer()
    scorer.model = lambda **inputs: SimpleNamespace(logits=torch.zeros((inputs["input_ids"].shape[0], 1)))
    assert scorer.compute_relevance_scores("q", ["a", "b"]) == [0.5, 0.5]
    assert calls == [1]


def test_the_embedding_endpoint_releases_after_a_pass(monkeypatch) -> None:
    calls = _count(monkeypatch, embedding_endpoint)
    monkeypatch.setattr(embedding_endpoint, "_get_local_embedding_model", lambda: (_Tokenizer(), _embed_model, torch.device("cpu"), 4))
    vectors, dim = embedding_endpoint._local_embed(["text"], True)
    assert dim == 4 and len(vectors) == 1
    assert calls == [1]


def test_the_in_process_embedder_releases_after_a_batch(monkeypatch) -> None:
    calls = _count(monkeypatch, gpu)
    manager = SimpleNamespace(get_embedding_model=lambda: (_Tokenizer(), _embed_model, torch.device("cpu"), 4))
    monkeypatch.setattr(state, "get_model_manager", lambda: manager)
    client = EmbeddingClient.__new__(EmbeddingClient)
    vectors = asyncio.run(client._local_embed(["a", "b"]))
    assert len(vectors) == 2
    assert calls == [1]


def test_releasing_never_fails_a_request(monkeypatch) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)

    def _broken() -> None:
        raise RuntimeError("no device")

    monkeypatch.setattr(torch.mps, "empty_cache", _broken)
    gpu.release_gpu_cache()
