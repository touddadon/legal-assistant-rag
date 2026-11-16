from __future__ import annotations

import secrets
from datetime import date
from fastapi import APIRouter, Depends, File, Form, Header, HTTPException, UploadFile, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.entities import Document
from app.rag.service import RAGService
from app.retrieval.hybrid import HybridRetriever
from app.schemas.api import AskRequest, AskResponse, DocumentFragments, DocumentResponse, Fragment, SearchRequest, SearchResponse
from app.storage.db import SessionLocal, session_scope

router = APIRouter()
service: RAGService | None = None


def get_db():
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def auth(x_api_key: str | None = Header(default=None)) -> str:
    if settings.api_key and not secrets.compare_digest(x_api_key or "", settings.api_key):
        raise HTTPException(status_code=401, detail="Требуется API key")
    return "default"


def get_service() -> RAGService:
    global service
    if service is None:
        retriever = HybridRetriever()
        with session_scope() as session:
            retriever.rebuild(session)
        service = RAGService(retriever)
    return service


@router.post("/documents", response_model=DocumentResponse, status_code=status.HTTP_201_CREATED)
async def upload_document(file: UploadFile = File(...), title: str | None = Form(default=None), version: str = Form(default="unknown"), jurisdiction: str | None = Form(default=None), effective_from: date | None = Form(default=None), effective_to: date | None = Form(default=None), owner: str = Depends(auth), db: Session = Depends(get_db), app_service: RAGService = Depends(get_service)):
    content = await file.read(settings.max_upload_bytes + 1)
    if len(content) > settings.max_upload_bytes:
        raise HTTPException(status_code=413, detail="Файл превышает допустимый размер")
    try:
        return app_service.ingest(db, file.filename or "upload.txt", content, title, version, jurisdiction, effective_from, effective_to, owner)
    except ValueError as exc:
        raise HTTPException(status_code=415, detail=str(exc)) from exc


@router.get("/documents", response_model=list[DocumentResponse])
def list_documents(owner: str = Depends(auth), db: Session = Depends(get_db)):
    return [RAGService(None).document_response(d) for d in db.scalars(select(Document).where(Document.owner == owner)).all()]


@router.get("/documents/{document_id}", response_model=DocumentResponse)
def document_metadata(document_id: str, owner: str = Depends(auth), db: Session = Depends(get_db)):
    document = db.get(Document, document_id)
    if not document or document.owner != owner:
        raise HTTPException(status_code=404, detail="Документ не найден")
    return RAGService(None).document_response(document)


@router.get("/documents/{document_id}/fragments", response_model=DocumentFragments)
def document_fragments(document_id: str, owner: str = Depends(auth), db: Session = Depends(get_db)):
    """Документ целиком — по фрагментам, как он проиндексирован: для просмотра источника в интерфейсе."""
    document = db.get(Document, document_id)
    if not document or document.owner != owner:
        raise HTTPException(status_code=404, detail="Документ не найден")
    fragments = [Fragment(chunk_id=c.id, ordinal=c.ordinal, text=c.text, page=c.page, article=c.article, paragraph=c.paragraph) for c in sorted(document.chunks, key=lambda c: c.ordinal)]
    return DocumentFragments(document=RAGService(None).document_response(document), fragments=fragments)


@router.delete("/documents/{document_id}", status_code=204)
def delete_document(document_id: str, owner: str = Depends(auth), db: Session = Depends(get_db), app_service: RAGService = Depends(get_service)):
    if not app_service.delete(db, document_id, owner):
        raise HTTPException(status_code=404, detail="Документ не найден")


@router.post("/search", response_model=SearchResponse)
def search(request: SearchRequest, owner: str = Depends(auth), app_service: RAGService = Depends(get_service)):
    return app_service.search(request.query, request.top_k, owner, request.jurisdiction, request.as_of)


@router.post("/ask", response_model=AskResponse)
async def ask(request: AskRequest, owner: str = Depends(auth), app_service: RAGService = Depends(get_service)):
    history = [(turn.role, turn.content) for turn in request.history]
    return await app_service.ask(request.question, request.top_k, owner, request.jurisdiction, request.as_of, history)
