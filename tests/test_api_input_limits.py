"""Oversized inputs are refused at the schema, before any embedding, rerank or model work."""

import pytest
from pydantic import ValidationError

from app.api.v1.endpoints.embedding import BatchEmbeddingRequest, EmbeddingRequest
from app.api.v1.endpoints.pipelines import PipelineChatRequest
from app.api.v1.endpoints.retrieval import QueryRequest


def test_chat_query_is_bounded():
    PipelineChatRequest(query="q" * 6000, user_id="u", org_id="o")
    with pytest.raises(ValidationError):
        PipelineChatRequest(query="q" * 6001, user_id="u", org_id="o")
    with pytest.raises(ValidationError):
        PipelineChatRequest(query="", user_id="u", org_id="o")


def test_retrieval_and_embedding_inputs_are_bounded():
    with pytest.raises(ValidationError):
        QueryRequest(query="q" * 6001, org_id="o")
    with pytest.raises(ValidationError):
        EmbeddingRequest(text="t" * 6001)
    BatchEmbeddingRequest(texts=["t"] * 512)
    with pytest.raises(ValidationError):
        BatchEmbeddingRequest(texts=["t"] * 513)
    with pytest.raises(ValidationError):
        BatchEmbeddingRequest(texts=["t" * 6001])


def test_cds_hooks_question_is_bounded():
    from app.api.cds import CdsContext

    CdsContext(question="q" * 6000)
    with pytest.raises(ValidationError):
        CdsContext(question="q" * 6001)
