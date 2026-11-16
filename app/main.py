from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse

from app.api import routes
from app.core.config import settings
from app.ingestion.preload import preload_knowledge_base
from app.rag.service import RAGService
from app.retrieval.hybrid import HybridRetriever
from app.storage.db import init_db, session_scope


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    retriever = HybridRetriever()
    with session_scope() as session:
        retriever.rebuild(session)
    service = RAGService(retriever)
    if settings.kb_path:
        preload_knowledge_base(service, Path(settings.kb_path))
    routes.service = service
    yield


app = FastAPI(title=settings.app_name, version="0.1.0", description="Evidence-grounded legal RAG assistant", lifespan=lifespan)
app.include_router(routes.router)


@app.get("/", include_in_schema=False)
def workspace():
    return FileResponse(Path(__file__).parent / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/ready")
def ready():
    return {"status": "ready" if routes.service else "starting"}
