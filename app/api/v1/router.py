from fastapi import APIRouter
from app.api.v1.endpoints import differential, embedding, preprocessing, retrieval, storage, dashboard, pipelines, feedback, revocations

api_router = APIRouter()

# Include all endpoint routers
api_router.include_router(embedding.router, prefix="/embedding", tags=["embedding"])
api_router.include_router(preprocessing.router, prefix="/preprocessing", tags=["preprocessing"])
api_router.include_router(retrieval.router, prefix="/retrieval", tags=["retrieval"])
api_router.include_router(storage.router, prefix="/storage", tags=["storage"])
api_router.include_router(dashboard.router, prefix="/dashboard", tags=["dashboard"])
api_router.include_router(pipelines.router, prefix="/pipelines", tags=["pipelines"])
api_router.include_router(feedback.router, prefix="/pipelines/traces", tags=["feedback"])
api_router.include_router(differential.router, prefix="/differential", tags=["differential"])
api_router.include_router(revocations.router, prefix="/auth/revocations", tags=["auth"])
