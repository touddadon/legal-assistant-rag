from __future__ import annotations

from datetime import date
from typing import Any, Literal
from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    query: str = Field(min_length=2, max_length=2000)
    top_k: int = Field(default=8, ge=1, le=50)
    jurisdiction: str | None = None
    as_of: date | None = None


class Citation(BaseModel):
    document_id: str
    version: str
    chunk_id: str
    title: str
    page: int | None = None
    article: str | None = None
    paragraph: str | None = None
    exact_quote: str
    quote_verified: bool = True  # False — модель не дала дословной цитаты, exact_quote — начало фрагмента
    fragment: str | None = None  # весь текст фрагмента — чтобы развернуть цитату в интерфейсе
    source_reference: str | None = None


class SearchResult(BaseModel):
    chunk_id: str
    document_id: str
    title: str
    text: str
    score: float
    page: int | None = None
    article: str | None = None
    version: str


class SearchResponse(BaseModel):
    results: list[SearchResult]
    retrieval_metadata: dict[str, Any]


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=20000)


class AskRequest(BaseModel):
    question: str = Field(min_length=3, max_length=4000)
    # предыдущие реплики диалога (без текущего вопроса); сервер состояние не хранит
    history: list[ChatTurn] = Field(default_factory=list, max_length=40)
    top_k: int = Field(default=8, ge=1, le=30)
    jurisdiction: str | None = None
    as_of: date | None = None


class AskResponse(BaseModel):
    question: str
    status: str
    answer: str
    claims: list[str]
    citations: list[Citation]
    missing_information: list[str]
    limitations: list[str]
    retrieval_metadata: dict[str, Any]
    request_id: str


class DocumentResponse(BaseModel):
    id: str
    title: str
    filename: str
    version: str
    jurisdiction: str | None
    effective_from: date | None
    effective_to: date | None
    owner: str
    scanned: bool = False
    chunks: int = 0


class Fragment(BaseModel):
    chunk_id: str
    ordinal: int
    text: str
    page: int | None = None
    article: str | None = None
    paragraph: str | None = None


class DocumentFragments(BaseModel):
    document: DocumentResponse
    fragments: list[Fragment]
