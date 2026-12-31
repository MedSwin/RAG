"""Embedding client adapter with retries, provider-aware payloads, and local fallback.

Azure Foundry can expose Cohere Embed v4 through more than one wire contract:

* Foundry model-inference/OpenAI-style embeddings: ``input`` + optional
  ``query``/``document`` intent.
* Cohere-native deployment endpoints such as ``.../v1/embed`` or ``.../v2/embed``:
  ``texts`` + required ``search_query``/``search_document`` intent.

Stored-corpus writers pass ``document`` explicitly. When a cloud caller omits
intent, the adapter defaults to ``query`` because the shared online API use case
is retrieval. This keeps ordinary cloud chat aligned with the strict matrix
without relying on a benchmark-only environment override.
"""

import asyncio
import httpx
import logging
import os
from urllib.parse import urlsplit
from typing import List, Optional

import numpy as np

from app.core.config import settings
from app.services.adapters.limiter import request_with_model_rate_limit

logger = logging.getLogger(__name__)

_NATIVE_INPUT_TYPES = {
    "query": "search_query",
    "document": "search_document",
}


def _embedding_protocol(url: str) -> str:
    configured = (os.getenv("CLOUD_EMBEDDING_PROTOCOL") or "").strip().lower()
    aliases = {
        "cohere": "cohere_native",
        "cohere_v1": "cohere_native",
        "cohere_v2": "cohere_native",
        "native": "cohere_native",
        "foundry": "foundry_models",
        "foundry_models": "foundry_models",
        "generic": "foundry_models",
    }
    if configured:
        protocol = aliases.get(configured, configured)
        if protocol not in {"cohere_native", "foundry_models"}:
            raise ValueError(f"Unsupported CLOUD_EMBEDDING_PROTOCOL={configured}")
        return protocol
    path = urlsplit(url).path.rstrip("/").lower()
    if path.endswith("/v1/embed") or path.endswith("/v2/embed"):
        return "cohere_native"
    return "foundry_models"


def _auth_headers(protocol: str, api_key: Optional[str]) -> dict[str, str]:
    if not api_key:
        return {}
    if protocol != "cohere_native":
        return {"api-key": api_key}

    scheme = (os.getenv("CLOUD_EMBEDDING_AUTH_SCHEME") or "bearer").strip().lower()
    if scheme in {"bearer", "token"}:
        return {"Authorization": f"Bearer {api_key}"}
    if scheme in {"raw", "authorization"}:
        return {"Authorization": api_key}
    if scheme in {"api-key", "api_key", "apikey"}:
        return {"api-key": api_key}
    raise ValueError(f"Unsupported CLOUD_EMBEDDING_AUTH_SCHEME={scheme}")


class EmbeddingClient:
    """Client for embedding endpoints.

    Online cloud calls default to query intent. Corpus builders and ingestion
    paths must pass ``input_type=document`` explicitly, which is asserted by the
    publication contract and tests.
    """

    def __init__(
        self,
        base_url: str,
        timeout: int = None,
        model: Optional[str] = None,
        api_key: Optional[str] = None,
    ):
        if settings.CLOUD_MODE and settings.cloud_provider() == "bedrock":
            self.base_url = f"bedrock://{settings.AWS_BEDROCK_REGION}"
            self.model = model or settings.BEDROCK_EMBED_MODEL
            self.api_key = None
            self.protocol = "bedrock"
        elif settings.CLOUD_MODE:
            base_url = settings.cloud_embedding_url() or base_url
            self.base_url = base_url
            self.model = model or settings.CLOUD_EMBEDDING
            self.api_key = api_key or settings.AZURE_AI_FOUNDRY_API_KEY
            self.protocol = _embedding_protocol(self.base_url)
        else:
            self.base_url = base_url
            self.model = model or "default"
            self.api_key = api_key
            self.protocol = "local"
        self.timeout = timeout or settings.EMBED_TIMEOUT_S
        self.client = httpx.AsyncClient(timeout=self.timeout)
        self.rate_limit_key = f"embedding:{self.protocol}:{self.base_url}:{self.model}"
        self._prefer_inprocess_local = False

    def _wants_inprocess_local(self) -> bool:
        """Return True when local mode should embed with the loaded MedEmbed model."""
        if settings.CLOUD_MODE:
            return False
        if str(self.base_url).startswith("local://"):
            return True
        flag = os.getenv("LOCAL_INPROCESS_MODELS", "").strip().lower()
        if flag in {"1", "true", "yes"}:
            return True
        return bool(getattr(self, "_prefer_inprocess_local", False))

    def _payload(self, texts: List[str], input_type: Optional[str]) -> dict:
        if self.protocol == "cohere_native":
            native_type = _NATIVE_INPUT_TYPES.get(str(input_type or "").lower())
            if not native_type:
                raise ValueError(
                    "Cohere-native semantic-search embedding requires input_type=document or query; "
                    "corpus builders must use document and retrieval must use query"
                )
            return {
                "model": self.model,
                "texts": texts,
                "input_type": native_type,
                "truncate": "NONE",
                "embedding_types": ["float"],
                "output_dimension": settings.active_embedding_dimension(),
            }

        payload = {"input": texts, "model": self.model}
        if settings.CLOUD_MODE:
            if input_type:
                payload["input_type"] = input_type
            if settings.CLOUD_EMBEDDING_DIMENSION or self.model == "embed-v-4-0":
                payload["dimensions"] = settings.active_embedding_dimension()
        return payload

    async def embed(
        self,
        texts: List[str],
        request_id: Optional[str] = None,
        input_type: Optional[str] = None,
    ) -> List[np.ndarray]:
        """Generate embeddings for texts.

        Args:
            texts: Texts to embed.
            request_id: Optional trace identifier.
            input_type: Semantic-search intent. Use ``document`` for corpus
                chunks and ``query`` for online ANN lookup. In cloud mode a
                missing value resolves to the configured default, then to
                ``query``. ``text`` is supported only by the generic Foundry
                embeddings contract.
        """
        if not texts:
            return []
        from app.safety.patient_text import patient_text_for_model
        from app.services.medswin.governance import lead_with_caution, redact_phi_text

        texts = [
            lead_with_caution(redact_phi_text(patient_text_for_model(text or "")))
            for text in texts
        ]
        if self.protocol == "bedrock":
            return await self._embed_bedrock(texts, input_type)
        if settings.CLOUD_MODE and input_type is None:
            configured_default = (settings.CLOUD_EMBEDDING_DEFAULT_INPUT_TYPE or "").strip().lower()
            input_type = configured_default or "query"
        if input_type not in {None, "query", "document", "text"}:
            raise ValueError("input_type must be query, document, text, or None")
        if self._wants_inprocess_local():
            local = await self._local_embed(texts)
            if local is None:
                raise RuntimeError("In-process local embedding model is unavailable")
            return local

        payload = self._payload(texts, input_type)
        headers = _auth_headers(self.protocol, self.api_key)
        if request_id:
            headers["X-Request-ID"] = request_id

        try:
            logger.debug(
                "Calling embedding service at %s for %s texts (protocol=%s input_type=%s)",
                self.base_url,
                len(texts),
                self.protocol,
                input_type,
            )
            response = await request_with_model_rate_limit(
                self.client,
                self.base_url,
                rate_limit_key=self.rate_limit_key,
                logger=logger,
                json=payload,
                headers=headers,
            )
            response.raise_for_status()
            embeddings = _parse_embedding_response(response.json())
            if len(embeddings) != len(texts):
                raise RuntimeError(
                    f"Embedding service returned {len(embeddings)} vectors for {len(texts)} inputs"
                )
            expected_dim = settings.active_embedding_dimension() if settings.CLOUD_MODE else None
            if expected_dim and any(len(vector) != expected_dim for vector in embeddings):
                dimensions = sorted({len(vector) for vector in embeddings})
                raise RuntimeError(
                    f"Embedding service returned dimensions {dimensions}; expected {expected_dim}"
                )
            return embeddings
        except Exception as exc:
            if settings.CLOUD_MODE:
                logger.error("Embedding request failed: %s", exc)
                raise
            local = await self._local_embed(texts)
            if local is not None:
                if _stick_to_local_embed(exc):
                    self._prefer_inprocess_local = True
                logger.warning(
                    "HTTP embedding at %s failed (%s); using locally loaded ModelManager",
                    self.base_url,
                    exc,
                )
                return local
            logger.error("Embedding request failed: %s", exc)
            raise

    async def _embed_bedrock(self, texts: List[str], input_type: Optional[str]) -> List[np.ndarray]:
        from app.services.adapters.bedrock import (
            MAX_EMBED_BATCH,
            BedrockRuntime,
            embed_request,
            parse_embed_response,
        )

        intent = input_type or (settings.CLOUD_EMBEDDING_DEFAULT_INPUT_TYPE or "").strip().lower() or "query"
        if intent == "text":
            raise ValueError("Bedrock Cohere embed does not accept input_type=text")
        dimension = settings.active_embedding_dimension()
        runtime = getattr(self, "bedrock_runtime", None) or BedrockRuntime(settings.AWS_BEDROCK_REGION)
        loop = asyncio.get_running_loop()
        vectors: List[np.ndarray] = []
        for start in range(0, len(texts), MAX_EMBED_BATCH):
            batch = texts[start : start + MAX_EMBED_BATCH]
            body = embed_request(batch, intent, dimension)

            def _invoke(body=body):
                return runtime.invoke_model(self.model, body)

            payload = await loop.run_in_executor(None, _invoke)
            rows = parse_embed_response(payload, len(batch), dimension)
            vectors.extend(np.array(row, dtype=np.float32) for row in rows)
        return vectors

    async def _local_embed(self, texts: List[str]) -> Optional[List[np.ndarray]]:
        """Use the process-local embedding model when the HTTP endpoint is down."""
        try:
            from app.core import gpu
            from app.core.state import get_model_manager
            import torch

            tokenizer, embed_model, device, _dim = get_model_manager().get_embedding_model()
        except Exception as exc:  # noqa: BLE001
            logger.debug("Local embedding model is not available: %s", exc)
            return None

        loop = asyncio.get_running_loop()

        def _encode() -> List[np.ndarray]:
            # Keep each forward pass inside a 32-text slice so a 200-passage
            # ingestion batch does not allocate one giant MPS activation.
            batch_size = 32
            vectors: List[np.ndarray] = []
            with torch.no_grad():
                for start in range(0, len(texts), batch_size):
                    batch = texts[start : start + batch_size]
                    inputs = tokenizer(
                        batch,
                        truncation=True,
                        padding=True,
                        max_length=settings.MAX_SEQUENCE_LENGTH,
                        return_tensors="pt",
                    )
                    inputs = {key: value.to(device) for key, value in inputs.items()}
                    outputs = embed_model(**inputs)
                    pooled = _cls_pool(outputs.last_hidden_state)
                    vectors.extend(row.astype(np.float32) for row in pooled.cpu().numpy())
                    del inputs, outputs, pooled
            gpu.release_gpu_cache()
            return vectors

        return await loop.run_in_executor(None, _encode)

    async def close(self):
        await self.client.aclose()


def _stick_to_local_embed(exc: BaseException) -> bool:
    """Remember a refused embedding port so the next batch skips the handshake."""
    seen = set()
    stack = [exc]
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        if isinstance(current, httpx.ConnectTimeout):
            return False
        if isinstance(current, (httpx.ConnectError, ConnectionError)):
            return True
        stack.append(getattr(current, "__cause__", None))
        stack.append(getattr(current, "__context__", None))
    text = str(exc).lower()
    return "connection refused" in text or "all connection attempts failed" in text


def _parse_embedding_response(data) -> List[np.ndarray]:
    """Parse generic Foundry, Cohere v1, and Cohere v2 float responses."""
    embeddings: List[np.ndarray] = []
    if isinstance(data, dict) and "data" in data:
        for item in data["data"]:
            if isinstance(item, dict) and "embedding" in item:
                embeddings.append(np.array(item["embedding"], dtype=np.float32))
        return embeddings

    if isinstance(data, dict) and "embeddings" in data:
        raw = data["embeddings"]
        if isinstance(raw, dict):
            raw = raw.get("float") or raw.get("float_") or []
        if isinstance(raw, list):
            return [np.array(emb, dtype=np.float32) for emb in raw]

    if isinstance(data, list):
        return [np.array(emb, dtype=np.float32) for emb in data]
    return embeddings


def _cls_pool(token_embeddings, attention_mask=None):
    from app.models.pooling import cls_pool

    return cls_pool(token_embeddings, attention_mask)
