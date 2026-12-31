from fastapi import APIRouter, HTTPException, Depends, BackgroundTasks, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
import logging
from datetime import datetime, timezone
import asyncio

from app.safety.patient_text import chart_names_for_batch, document_texts_for_embedding
from app.api.errors import documented
from app.api.tenant import (
    bind_body_org,
    bind_org,
    given_reason,
    require_access_reason,
    require_care_team,
    require_operator,
    subject_identity,
)
from app.core.config import settings
from app.core.database import get_database
from app.schemas.enums import SourceType
from app.services.adapters.embedding import EmbeddingClient
from app.services.storage import StorageService

logger = logging.getLogger(__name__)
router = APIRouter()

_CHUNK_ID_KEYS = {"chunk_id", "doc_id", "org_id", "patient_id", "user_id", "source_type", "_id"}


def _public_chunk(chunk: Dict[str, Any]) -> Dict[str, Any]:
    """Return a chunk copy. Drop a phone, an email, an MRN, or a labelled date of birth."""
    from app.services.medswin.governance import redact_phi_text

    public = dict(chunk)
    for key in ("text", "content"):
        value = public.get(key)
        if isinstance(value, str):
            public[key] = redact_phi_text(value)
    metadata = public.get("metadata")
    if isinstance(metadata, dict):
        cleaned: Dict[str, Any] = {}
        for key, value in metadata.items():
            if isinstance(value, str) and key not in _CHUNK_ID_KEYS:
                cleaned[key] = redact_phi_text(value)
            else:
                cleaned[key] = value
        public["metadata"] = cleaned
    return public


class StoreChunksRequest(BaseModel):
    """Request model for normalizing, embedding, and storing tenant chunks."""
    org_id: str = Field(min_length=1)
    chunks: List[Dict[str, Any]] = Field(min_length=1)
    batch_size: int = Field(default=100, ge=1, le=1000)
    source_type: SourceType = SourceType.LIT


class StoreChunksResponse(BaseModel):
    success_count: int
    skipped_count: int = 0
    failed_count: int
    total_chunks: int
    collection_name: str
    message: str


class BuildIndexRequest(BaseModel):
    """Request model for rebuilding the shared ordinary HNSW index."""
    index_path: Optional[str] = None
    mapping_path: Optional[str] = None
    force_rebuild: bool = False
    org_id: Optional[str] = None


class BuildIndexResponse(BaseModel):
    success: bool
    index_path: str
    mapping_path: str
    total_vectors: int
    message: str


class RefreshEmbeddingsRequest(BaseModel):
    batch_size: Optional[int] = Field(None, ge=1, le=1000)
    org_id: str = Field(min_length=1)


class BenchmarkResetRequest(BaseModel):
    org_id: str
    remove_indexes: bool = True


class StorageStats(BaseModel):
    total_chunks: int
    total_embeddings: int
    source_counts: Dict[str, int] = Field(default_factory=dict)
    active_embeddings: int = 0
    stale_embeddings: int = 0
    cloud_mode: bool = False
    active_embedding_model: Optional[str] = None
    active_embedding_space: Optional[str] = None
    active_embedding_dim: Optional[int] = None
    embedding_refresh: Dict[str, Any] = Field(default_factory=dict)
    index_exists: bool
    index_manifest_path: Optional[str] = None
    index_manifest: Optional[Dict[str, Any]] = None
    index_provenance_valid: bool = False
    index_provenance_error: Optional[str] = None
    index_size: Optional[int] = None
    active_doc_ids: List[str] = Field(default_factory=list)
    last_updated: Optional[datetime] = None


_storage_service = StorageService()
# Organisations with an embedding refresh in progress in this process.
_REFRESHING: set = set()
# API audit F-12: the latest refresh job per organisation, and the running tasks (kept referenced so
# the event loop does not drop them).
_REFRESH_JOBS: Dict[str, Dict[str, Any]] = {}
_REFRESH_TASKS: set = set()
# Index fields that name every tenant's documents and server paths (API audit F-11).
_OPERATOR_ONLY_STATS = ("index_manifest", "index_manifest_path", "active_doc_ids")


def get_storage_service() -> StorageService:
    return _storage_service


def _is_operator(http_request: Request) -> bool:
    try:
        require_operator(http_request)
    except HTTPException:
        return False
    return True


def _is_chart(chunk: Dict[str, Any]) -> bool:
    return str(chunk.get("source_type") or "").upper() == "EMR"


# Fields that decide how far a passage is trusted and how it ranks. Only an operator may set them;
# for anyone else the server assigns them, so a clinician cannot plant a top-ranked "guideline".
_TRUST_FIELDS = ("source_reliability", "evidence_grade", "created_at", "embedding", "embedding_model", "embedding_space", "tokenized_text")


def _requests_trusted_source(request: StoreChunksRequest) -> bool:
    """A guideline, safety or chart source, at request or chunk level."""
    trusted = {SourceType.CPG.value, SourceType.SAFETY.value, SourceType.EMR.value}
    if request.source_type.value in trusted:
        return True
    return any(str(raw.get("source_type") or "").upper() in trusted for raw in request.chunks)


def _links_non_chart_to_patient(raw: Dict[str, Any], default_source: SourceType) -> bool:
    """Literature (or any non-chart chunk) carrying a patient id. Chart rows are gated separately."""
    source = str(raw.get("source_type") or default_source.value).upper()
    metadata = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
    linked = str(raw.get("patient_id") or metadata.get("patient_id") or "").strip()
    return source != SourceType.EMR.value and bool(linked)


def _requests_chart(request: StoreChunksRequest) -> bool:
    if request.source_type == SourceType.EMR:
        return True
    return any(str(raw.get("source_type") or "").upper() == SourceType.EMR.value for raw in request.chunks)


def _schedule_shared_index_rebuild(
    background_tasks: BackgroundTasks,
    http_request: Request,
    storage_service: StorageService,
) -> bool:
    """Rebuild the shared index only for an operator or a local caller."""
    try:
        require_operator(http_request)
    except HTTPException:
        return False
    background_tasks.add_task(
        storage_service.build_hnsw_index_async,
        force_rebuild=True,
        org_id=None,
    )
    return True


def cleanup_storage_service() -> None:
    _storage_service.cleanup()


def _normalize_chunk(raw: Dict[str, Any], org_id: str, source_type: SourceType) -> Dict[str, Any]:
    """Translate legacy preprocessing records into the production Chunk schema."""
    chunk = dict(raw)
    metadata = dict(chunk.get("metadata") or {})
    embedded_org = str(chunk.get("org_id") or org_id).strip()
    if embedded_org != org_id:
        raise HTTPException(status_code=400, detail="All chunks must match request org_id")

    chunk_id = str(chunk.get("chunk_id") or metadata.get("chunk_id") or "").strip()
    text = str(chunk.get("text") or chunk.get("content") or "").strip()
    doc_id = str(chunk.get("doc_id") or metadata.get("parent_id") or chunk_id).strip()
    if not chunk_id:
        raise HTTPException(status_code=400, detail="Each chunk requires chunk_id or metadata.chunk_id")
    if not text:
        raise HTTPException(status_code=400, detail=f"Chunk {chunk_id} has no text/content")
    if not doc_id:
        raise HTTPException(status_code=400, detail=f"Chunk {chunk_id} has no document identity")

    raw_source = chunk.get("source_type") or source_type.value
    try:
        normalized_source = SourceType(str(raw_source).upper())
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"Chunk {chunk_id} has invalid source_type {raw_source!r}") from exc

    patient_id = str(chunk.get("patient_id") or metadata.get("patient_id") or "").strip()
    if normalized_source == SourceType.EMR and not patient_id:
        raise HTTPException(status_code=400, detail=f"Chunk {chunk_id} is a chart row and requires patient_id")

    reliability_defaults = {
        SourceType.CPG: settings.SOURCE_CPG_SCORE,
        SourceType.EMR: settings.SOURCE_EMR_SCORE,
        SourceType.LIT: settings.SOURCE_LIT_SCORE,
        SourceType.SAFETY: settings.EBM_SAFETY_WEIGHT,
    }
    reliability = float(chunk.get("source_reliability", reliability_defaults[normalized_source]))
    grade = chunk.get("evidence_grade")
    if not isinstance(grade, dict):
        grade = {
            "label": normalized_source.value.lower(),
            "score": reliability,
            "source_reliability": reliability,
        }

    return {
        **chunk,
        "chunk_id": chunk_id,
        "doc_id": doc_id,
        "org_id": org_id,
        "source_type": normalized_source.value,
        "text": text,
        "content": text,
        "patient_id": patient_id or None,
        "section": chunk.get("section") or metadata.get("section"),
        "source_reliability": reliability,
        "evidence_grade": grade,
        "tokenized_text": chunk.get("tokenized_text") or text.lower().split(),
        "metadata": metadata,
        "created_at": chunk.get("created_at") or datetime.now(timezone.utc),
    }


async def _attach_missing_embeddings(chunks: List[Dict[str, Any]], batch_size: int) -> None:
    """Make preprocessing→storage immediately retrievable instead of storing stale chunks."""
    expected_dim = settings.active_embedding_dimension()
    missing = [
        chunk
        for chunk in chunks
        if not isinstance(chunk.get("embedding"), list)
        or len(chunk.get("embedding") or []) != expected_dim
        or chunk.get("embedding_model") != settings.active_embedding_model()
        or chunk.get("embedding_space") != settings.active_embedding_space()
    ]
    if not missing:
        return

    # Names are collected per patient over every batch before the first embedding call.
    coll = get_database()["chunks"]
    names = await chart_names_for_batch(coll, missing)
    client = EmbeddingClient(settings.active_embedding_url())
    try:
        for start in range(0, len(missing), batch_size):
            batch = missing[start : start + batch_size]
            vectors = await client.embed(
                document_texts_for_embedding(batch, names_by_patient=names),
                input_type="document" if settings.CLOUD_MODE else None,
            )
            if len(vectors) != len(batch):
                raise RuntimeError(f"Embedding service returned {len(vectors)} vectors for {len(batch)} chunks")
            for chunk, vector in zip(batch, vectors):
                chunk["embedding"] = vector.tolist()
                chunk["embedding_model"] = settings.active_embedding_model()
                chunk["embedding_dim"] = int(len(vector))
                chunk["embedding_space"] = settings.active_embedding_space()
                chunk["embedding_updated_at"] = datetime.now(timezone.utc)
    finally:
        await client.close()


def _stale_refresh_filter(org_id: str, *, include_charts: bool) -> Dict[str, Any]:
    """Select stale vectors. A clinician refresh does not read chart text."""
    expected_dim = settings.active_embedding_dimension()
    stale_filter: Dict[str, Any] = {
        "org_id": org_id,
        "$or": [
            {"embedding": {"$exists": False}},
            {"embedding": []},
            {"embedding_space": {"$ne": settings.active_embedding_space()}},
            {"embedding_model": {"$ne": settings.active_embedding_model()}},
            {"embedding_dim": {"$ne": expected_dim}},
        ],
    }
    if not include_charts:
        stale_filter["source_type"] = {"$ne": "EMR"}
    return stale_filter


async def _refresh_tenant_embeddings(
    org_id: str,
    batch_size: int,
    *,
    include_charts: bool = False,
    progress: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Refresh one tenant in place without ever publishing a tenant-only ANN."""
    db = get_database()
    coll = db["chunks"]
    stale_filter = _stale_refresh_filter(org_id, include_charts=include_charts)
    stale = await coll.count_documents(stale_filter)
    if progress is not None:
        progress["stale"] = int(stale)
    updated = 0
    client = EmbeddingClient(settings.active_embedding_url())
    try:
        while True:
            rows = await coll.find(stale_filter).limit(batch_size).to_list(length=batch_size)
            if not rows:
                break
            texts = [str(row.get("text") or row.get("content") or "") for row in rows]
            if any(not text.strip() for text in texts):
                raise RuntimeError("Cannot refresh embeddings for chunks with empty text")
            names = await chart_names_for_batch(coll, rows)
            vectors = await client.embed(
                document_texts_for_embedding(rows, names_by_patient=names),
                input_type="document" if settings.CLOUD_MODE else None,
            )
            if len(vectors) != len(rows):
                raise RuntimeError(f"Embedding service returned {len(vectors)} vectors for {len(rows)} chunks")
            for row, vector in zip(rows, vectors):
                await coll.update_one(
                    {"_id": row["_id"]},
                    {"$set": {
                        "embedding": vector.tolist(),
                        "embedding_model": settings.active_embedding_model(),
                        "embedding_dim": int(len(vector)),
                        "embedding_space": settings.active_embedding_space(),
                        "embedding_updated_at": datetime.now(timezone.utc),
                    }},
                )
                updated += 1
            if progress is not None:
                progress["updated"] = updated
            if settings.CLOUD_MODE and settings.CLOUD_EMBED_BATCH_DELAY_S > 0:
                await asyncio.sleep(settings.CLOUD_EMBED_BATCH_DELAY_S)
    finally:
        await client.close()
    return {
        "running": False,
        "ready": True,
        "org_id": org_id,
        "stale": int(stale),
        "updated": updated,
        "embedding_space": settings.active_embedding_space(),
        "completed_at": datetime.now(timezone.utc),
    }


@router.post("/chunks", response_model=StoreChunksResponse)
async def store_chunks(
    request: StoreChunksRequest,
    background_tasks: BackgroundTasks,
    http_request: Request,
    storage_service: StorageService = Depends(get_storage_service),
):
    """Normalize, document-embed, persist, then rebuild the shared ANN."""
    request = bind_body_org(http_request, request)
    operator = _is_operator(http_request)
    if _requests_chart(request) and not operator:
        raise HTTPException(status_code=403, detail="An operator role is required to store a chart")
    if _requests_trusted_source(request) and not operator:
        raise HTTPException(status_code=403, detail="An operator role is required to store guideline or safety sources")
    if not operator and any(_links_non_chart_to_patient(raw, request.source_type) for raw in request.chunks):
        raise HTTPException(status_code=403, detail="An operator role is required to link non-chart text to a patient")
    raw_chunks = request.chunks if operator else [
        {key: value for key, value in raw.items() if key not in _TRUST_FIELDS} for raw in request.chunks
    ]
    try:
        normalized = [_normalize_chunk(raw, request.org_id, request.source_type) for raw in raw_chunks]
        await _attach_missing_embeddings(normalized, request.batch_size)
        result = await storage_service.store_chunks(
            chunks=normalized,
            collection_name="chunks",
            batch_size=request.batch_size,
        )
        scheduled = False
        if result["success_count"] > 0:
            scheduled = _schedule_shared_index_rebuild(background_tasks, http_request, storage_service)
        rebuild_note = (
            " The shared index rebuild is scheduled."
            if scheduled
            else " The shared index was not rebuilt."
        )
        return StoreChunksResponse(
            success_count=result["success_count"],
            skipped_count=result.get("skipped_count", 0),
            failed_count=result["failed_count"],
            total_chunks=len(normalized),
            collection_name="chunks",
            message=(
                f"Stored {result['success_count']} new chunks, skipped "
                f"{result.get('skipped_count', 0)} existing chunks, and failed {result['failed_count']}."
                f"{rebuild_note}"
            ),
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Error storing chunks: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to store chunks")


@router.post("/index/build", response_model=BuildIndexResponse)
async def build_index(
    request: BuildIndexRequest,
    http_request: Request,
    storage_service: StorageService = Depends(get_storage_service),
):
    """Rebuild the one shared ordinary ANN over all active tenant vectors."""
    require_operator(http_request)
    if request.org_id:
        raise HTTPException(
            status_code=400,
            detail="The shared index is not limited to one organisation",
        )
    if request.index_path or request.mapping_path:
        raise HTTPException(status_code=400, detail="The index path comes from the server configuration")
    try:
        result = await storage_service.build_hnsw_index_async(
            index_path=settings.HNSW_INDEX_PATH,
            mapping_path=settings.HNSW_MAPPING_PATH,
            force_rebuild=request.force_rebuild,
            org_id=None,
        )
        if not result["success"]:
            # A failed build is an error response, not a 200 carrying success false (F-13).
            logger.error("Index build failed: %s", result.get("message"))
            raise HTTPException(status_code=500, detail="The index build failed; the server log has the reason")
        return BuildIndexResponse(
            success=result["success"],
            index_path=result["index_path"],
            mapping_path=result["mapping_path"],
            total_vectors=result["total_vectors"],
            message=result["message"],
        )
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Error building index: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to build index")


@router.post(
    "/embeddings/refresh",
    status_code=202,
    responses=documented(409, "A refresh is already running for this organisation."),
)
async def refresh_cloud_embeddings(
    request: RefreshEmbeddingsRequest,
    http_request: Request,
    storage_service: StorageService = Depends(get_storage_service),
):
    """Start re-embedding one organisation's stale chunks, then rebuild the shared index.

    Operator only, one refresh per organisation at a time, and run as a background job (API audit
    F-12): inside the request a whole tenant was re-embedded while the connection waited, for hours
    in cloud mode. Answers 202 with the job; poll the Location URL until `state` is done or failed.
    """
    request = bind_body_org(http_request, request)
    require_operator(http_request)
    if request.org_id in _REFRESHING:
        raise HTTPException(status_code=409, detail="An embedding refresh is already running for this organisation")
    _REFRESHING.add(request.org_id)
    job = {
        "org_id": request.org_id,
        "state": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
        "completed_at": None,
        "stale": None,
        "updated": 0,
        "index_rebuild": "pending",
        "error": None,
    }
    _REFRESH_JOBS[request.org_id] = job
    batch_size = max(1, int(request.batch_size or settings.CLOUD_EMBED_BATCH_SIZE))
    task = asyncio.create_task(_run_refresh(job, batch_size, storage_service))
    _REFRESH_TASKS.add(task)
    task.add_done_callback(_REFRESH_TASKS.discard)
    location = f"/api/v1/storage/embeddings/refresh/{request.org_id}"
    return JSONResponse(status_code=202, content=dict(job), headers={"Location": location})


async def _run_refresh(job: Dict[str, Any], batch_size: int, storage_service: StorageService) -> None:
    org_id = job["org_id"]
    try:
        result = await _refresh_tenant_embeddings(org_id, batch_size, include_charts=True, progress=job)
        job.update({"stale": result.get("stale"), "updated": result.get("updated"), "index_rebuild": "running"})
        built = await storage_service.build_hnsw_index_async(force_rebuild=True, org_id=None)
        if isinstance(built, dict) and built.get("success") is False:
            # The build reports some failures by its result, not by raising.
            logger.error("Index rebuild after the refresh for %s failed: %s", org_id, built.get("message") or built.get("error"))
            job.update({"state": "failed", "index_rebuild": "failed", "error": "The index rebuild failed; the server log has the reason"})
            return
        job.update({"state": "done", "index_rebuild": "done"})
    except Exception as exc:  # noqa: BLE001
        logger.error("Embedding refresh for %s failed: %s", org_id, exc, exc_info=True)
        job.update({"state": "failed", "error": "The refresh failed; the server log has the reason"})
    finally:
        job["completed_at"] = datetime.now(timezone.utc).isoformat()
        _REFRESHING.discard(org_id)


@router.get("/embeddings/refresh/{org_id}", responses=documented(404, "No refresh has run for this organisation."))
async def refresh_status(org_id: str, http_request: Request):
    """The latest embedding refresh job for one organisation (API audit F-12)."""
    org_id = bind_org(http_request, org_id)
    require_operator(http_request)
    job = _REFRESH_JOBS.get(org_id)
    if job is None:
        raise HTTPException(status_code=404, detail="No embedding refresh has run for this organisation")
    return dict(job)


@router.post("/benchmark/reset")
async def reset_benchmark_org(
    request: BenchmarkResetRequest,
    http_request: Request,
    storage_service: StorageService = Depends(get_storage_service),
):
    request = bind_body_org(http_request, request)
    require_operator(http_request)
    if not settings.SYSTEM_EVAL_MODE:
        # It deletes the org's traces and sessions and the shared index (API audit F-04); a clinical
        # deployment keeps those as its record.
        raise HTTPException(status_code=404, detail="Benchmark reset is available only in evaluation mode")
    try:
        result = await storage_service.clear_benchmark_org(
            org_id=request.org_id,
            remove_indexes=request.remove_indexes,
        )
        return {"success": True, **result}
    except Exception as exc:
        logger.error("Error resetting benchmark org: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to reset benchmark org")


@router.get("/stats", response_model=StorageStats)
async def get_storage_stats(
    org_id: str,
    http_request: Request,
    storage_service: StorageService = Depends(get_storage_service),
):
    org_id = bind_org(http_request, org_id)
    try:
        stats = await storage_service.get_storage_stats(org_id=org_id)
        if not _is_operator(http_request):
            for name in _OPERATOR_ONLY_STATS:
                stats.pop(name, None)
        return StorageStats(**stats)
    except Exception as exc:
        logger.error("Error getting storage stats: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to get storage stats")


@router.delete("/chunks")
async def clear_chunks(
    org_id: str,
    http_request: Request,
    collection_name: str = "chunks",
    storage_service: StorageService = Depends(get_storage_service),
):
    org_id = bind_org(http_request, org_id)
    require_operator(http_request)
    if collection_name != "chunks":
        # Audit traces, sessions and feedback are records, not content: they are not cleared here.
        raise HTTPException(status_code=400, detail="Only the chunks collection can be cleared")
    try:
        result = await storage_service.clear_chunks(collection_name, org_id=org_id)
        return {
            "success": True,
            "org_id": org_id,
            "message": f"Cleared {result['deleted_count']} chunks from {collection_name}",
            "deleted_count": result["deleted_count"],
        }
    except Exception as exc:
        logger.error("Error clearing chunks: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to clear chunks")


async def _orphan_chart_opened(http_request: Request, org_id: str) -> bool:
    """A chart row that names no patient: a signed operator reads it only with a recorded reason."""
    if not settings.ENABLE_AUTH:
        return True
    user = subject_identity(str(getattr(http_request.state, "user_id", "") or ""))
    if not user or not given_reason(http_request):
        return False
    await require_access_reason(http_request, org_id, user, "*")
    return True


def _patient_of(chunk: Dict[str, Any]) -> str:
    return str(chunk.get("patient_id") or (chunk.get("metadata") or {}).get("patient_id") or "")


@router.get("/chunks/{chunk_id}")
async def get_chunk(
    chunk_id: str,
    org_id: str,
    http_request: Request,
    storage_service: StorageService = Depends(get_storage_service),
):
    org_id = bind_org(http_request, org_id)
    try:
        chunk = await storage_service.get_chunk(chunk_id, org_id=org_id)
        # A passage tagged to a patient is patient text whatever its source type.
        private = bool(chunk) and (_is_chart(chunk) or bool(_patient_of(chunk)))
        if not chunk or (private and not _is_operator(http_request)):
            raise HTTPException(status_code=404, detail="Chunk not found")
        if private:
            if _patient_of(chunk):
                await require_care_team(http_request, _patient_of(chunk), org_id)
            elif not await _orphan_chart_opened(http_request, org_id):
                raise HTTPException(status_code=403, detail="Reading this chart row needs a reason in the X-Access-Reason header")
        return _public_chunk(chunk)
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Error getting chunk: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to get chunk")


@router.get("/chunks")
async def list_chunks(
    org_id: str,
    http_request: Request,
    skip: int = Query(0, ge=0),
    limit: int = Query(100, ge=1, le=1000),
    source: Optional[str] = None,
    task: Optional[str] = None,
    patient_id: Optional[str] = None,
    storage_service: StorageService = Depends(get_storage_service),
):
    org_id = bind_org(http_request, org_id)
    try:
        filters: Dict[str, Any] = {"org_id": org_id}
        if patient_id:
            # One chart at a time: its care team, or a reason recorded against that patient.
            if not _is_operator(http_request):
                raise HTTPException(status_code=403, detail="An operator role is required to list a chart")
            await require_care_team(http_request, patient_id, org_id)
            filters["$or"] = [{"patient_id": patient_id}, {"metadata.patient_id": patient_id}]
        elif settings.ENABLE_AUTH:
            filters["source_type"] = {"$ne": "EMR"}
            filters["patient_id"] = {"$in": [None, ""]}
            filters["metadata.patient_id"] = {"$in": [None, ""]}
        if source:
            filters["metadata.source"] = source
        if task:
            filters["metadata.task"] = task
        # One extra row says whether another page exists (API audit F-18: "total" was the page length).
        chunks = await storage_service.list_chunks(skip=skip, limit=limit + 1, filters=filters)
        has_more = len(chunks) > limit
        public = [_public_chunk(chunk) for chunk in chunks[:limit]]
        return {"chunks": public, "count": len(public), "has_more": has_more, "skip": skip, "limit": limit, "org_id": org_id}
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("Error listing chunks: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to list chunks")


@router.post("/validate")
async def validate_storage(
    org_id: str,
    http_request: Request,
    storage_service: StorageService = Depends(get_storage_service),
):
    org_id = bind_org(http_request, org_id)
    try:
        validation = await storage_service.validate_storage(org_id=org_id)
        return {
            "valid": validation["valid"],
            "issues": validation["issues"],
            "org_id": org_id,
            "chunk_count": validation["chunk_count"],
            "index_exists": validation["index_exists"],
            "index_valid": validation["index_valid"],
        }
    except Exception as exc:
        logger.error("Error validating storage: %s", exc, exc_info=True)
        raise HTTPException(status_code=500, detail="Failed to validate storage")