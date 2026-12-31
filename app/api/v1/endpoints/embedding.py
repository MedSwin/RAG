"""Embedding API aligned with the active local/cloud runtime."""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from typing import Annotated, List, Literal

import numpy as np
import torch
from fastapi import APIRouter, Depends, HTTPException, Request

from app.api.admission import caller_quota
from app.api.errors import documented
from app.api.tenant import require_operator_in_cloud
from pydantic import BaseModel, Field

from app.core.config import settings
from app.core.gpu import release_gpu_cache
from app.core.state import get_model_manager
from app.models.pooling import cls_pool
from app.services.adapters.embedding import EmbeddingClient

logger = logging.getLogger(__name__)
router = APIRouter()

# Free text sent here reaches the hosted embedder outside the governed chat path (API-18).
_OPERATOR_IN_CLOUD = [Depends(require_operator_in_cloud)]

EmbeddingIntent = Literal["query", "document"]


class EmbeddingRequest(BaseModel):
    text: str = Field(min_length=1, max_length=6000)
    normalize: bool = True
    input_type: EmbeddingIntent = "query"


class EmbeddingResponse(BaseModel):
    embedding: List[float]
    dimension: int
    model_name: str
    input_type: EmbeddingIntent


class BatchEmbeddingRequest(BaseModel):
    # One request may not hold the embedder for longer than one batch_size-sized pass allows.
    texts: List[Annotated[str, Field(min_length=1, max_length=6000)]] = Field(min_length=1, max_length=512)
    normalize: bool = True
    batch_size: int = Field(default=64, ge=1, le=512)
    input_type: EmbeddingIntent = "query"


class BatchEmbeddingResponse(BaseModel):
    embeddings: List[List[float]]
    dimension: int
    model_name: str
    count: int
    input_type: EmbeddingIntent


def _get_local_embedding_model():
    try:
        return get_model_manager().get_embedding_model()
    except Exception as exc:
        logger.error("Failed to get local embedding model: %s", exc)
        raise HTTPException(status_code=503, detail="Embedding model not available")


async def _cloud_embed(texts: List[str], input_type: EmbeddingIntent) -> List[List[float]]:
    client = EmbeddingClient(settings.active_embedding_url())
    try:
        vectors = await client.embed(texts, input_type=input_type)
    finally:
        await client.close()
    return [vector.astype(np.float32).tolist() for vector in vectors]


def _local_embed(texts: List[str], normalize: bool) -> tuple[List[List[float]], int]:
    from app.services.medswin.governance import lead_with_caution, redact_phi_text

    texts = [lead_with_caution(redact_phi_text(text or "")) for text in texts]
    tokenizer, embed_model, device, embedding_dim = _get_local_embedding_model()
    inputs = tokenizer(
        texts,
        truncation=True,
        padding=True,
        max_length=settings.MAX_SEQUENCE_LENGTH,
        return_tensors="pt",
    )
    inputs = {key: value.to(device) for key, value in inputs.items()}
    with torch.no_grad():
        outputs = embed_model(**inputs)
        embedding = cls_pool(outputs.last_hidden_state, inputs["attention_mask"])
        array = embedding.cpu().numpy().astype(np.float32)
    del inputs, outputs, embedding
    release_gpu_cache()
    return array.tolist(), int(embedding_dim)


# One local forward pass at a time: the passes share the GPU with the 7B and the verifier. Its own
# thread, so requests that are waiting hold no worker of the pool the claim verifier also uses.
_EMBED_EXECUTOR = ThreadPoolExecutor(max_workers=1, thread_name_prefix="local-embed")


async def _embed_off_loop(texts: List[str], normalize: bool) -> tuple[List[List[float]], int]:
    return await asyncio.get_running_loop().run_in_executor(_EMBED_EXECUTOR, _local_embed, texts, normalize)


_QUOTA = documented(
    429,
    "This caller has used the per-minute quota; retry after the Retry-After seconds.",
    headers={"Retry-After": {"schema": {"type": "integer"}, "description": "Seconds to wait"}},
)


@router.post("/embed", response_model=EmbeddingResponse, responses=_QUOTA, dependencies=_OPERATOR_IN_CLOUD)
async def embed_text(request: EmbeddingRequest, http_request: Request):
    caller = str(getattr(http_request.state, "user_id", "") or (http_request.client.host if http_request.client else "anonymous"))
    caller_quota.check(caller, "embedding-embed")
    try:
        if settings.CLOUD_MODE:
            from app.safety.patient_text import start

            await start("openai_compat", None, str(getattr(http_request.state, "org_id", "") or ""))
            vectors = await _cloud_embed([request.text], request.input_type)
            if len(vectors) != 1:
                raise RuntimeError("Embedding service did not return exactly one vector")
            return EmbeddingResponse(
                embedding=vectors[0],
                dimension=len(vectors[0]),
                model_name=settings.active_embedding_model(),
                input_type=request.input_type,
            )

        # Off the event loop, so a forward pass does not stall every other stream.
        vectors, dimension = await _embed_off_loop([request.text], request.normalize)
        return EmbeddingResponse(
            embedding=vectors[0],
            dimension=dimension,
            model_name=settings.EMBEDDING_MODEL_PATH,
            input_type=request.input_type,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Error embedding text: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Embedding failed")


@router.post("/embed/batch", response_model=BatchEmbeddingResponse, responses=_QUOTA, dependencies=_OPERATOR_IN_CLOUD)
async def embed_texts_batch(request: BatchEmbeddingRequest, http_request: Request):
    caller = str(getattr(http_request.state, "user_id", "") or (http_request.client.host if http_request.client else "anonymous"))
    caller_quota.check(caller, "embedding-batch")
    try:
        if settings.CLOUD_MODE:
            from app.safety.patient_text import start as start_patient_text

            await start_patient_text("openai_compat", None, str(getattr(http_request.state, "org_id", "") or ""))
        all_embeddings: List[List[float]] = []
        dimension = settings.active_embedding_dimension() if settings.CLOUD_MODE else 0
        for start in range(0, len(request.texts), request.batch_size):
            batch = request.texts[start : start + request.batch_size]
            if settings.CLOUD_MODE:
                batch_embeddings = await _cloud_embed(batch, request.input_type)
                if batch_embeddings:
                    dimension = len(batch_embeddings[0])
            else:
                batch_embeddings, dimension = await _embed_off_loop(batch, request.normalize)
            all_embeddings.extend(batch_embeddings)

        if len(all_embeddings) != len(request.texts):
            raise RuntimeError(
                f"Embedding runtime returned {len(all_embeddings)} vectors for {len(request.texts)} inputs"
            )
        return BatchEmbeddingResponse(
            embeddings=all_embeddings,
            dimension=dimension,
            model_name=settings.active_embedding_model() if settings.CLOUD_MODE else settings.EMBEDDING_MODEL_PATH,
            count=len(all_embeddings),
            input_type=request.input_type,
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Error embedding text batch: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Batch embedding failed")


@router.get("/info")
async def get_embedding_info():
    """Return active embedding identity without forcing unavailable local models."""
    if settings.CLOUD_MODE:
        if settings.cloud_provider() == "bedrock":
            model_path = f"bedrock://{settings.AWS_BEDROCK_REGION}"
            device = "bedrock"
        else:
            model_path = settings.active_embedding_url()
            device = "azure-foundry"
        return {
            "model_path": model_path,
            "model_name": settings.active_embedding_model(),
            "dimension": settings.active_embedding_dimension(),
            "device": device,
            "max_sequence_length": settings.MAX_SEQUENCE_LENGTH,
            "model_type": "cloud",
        }
    tokenizer, embed_model, device, embedding_dim = _get_local_embedding_model()
    return {
        "model_path": settings.EMBEDDING_MODEL_PATH,
        "model_name": settings.active_embedding_model(),
        "dimension": embedding_dim,
        "device": str(device),
        "max_sequence_length": settings.MAX_SEQUENCE_LENGTH,
        "model_type": type(embed_model).__name__,
        "tokenizer_type": type(tokenizer).__name__,
    }


from app.models.pooling import cls_pool
