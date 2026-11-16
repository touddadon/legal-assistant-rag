from __future__ import annotations

import hashlib
import logging
import re
import uuid
from datetime import date
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.chunking.legal import legal_chunks
from app.ingestion.parsers import parse_document
from app.models.entities import Chunk, Document
from app.retrieval.hybrid import HybridRetriever, SearchHit
from app.schemas.api import AskResponse, Citation, DocumentResponse, SearchResponse, SearchResult
from app.llm.provider import LLMProvider, StructuredAnswer
from app.verification.citations import CitationVerifier
from app.verification.evidence import EvidenceSufficiencyGate
from legal_rag.kb import strip_ai_instructions

logger = logging.getLogger(__name__)

ELLIPSIS_RE = re.compile(r"\s*(?:\.\.\.|…)\s*")
QUOTE_MARKS = "«»\"“”„' "
EXCERPT_CHARS = 400
NO_EVIDENCE_ANSWER = (
    "В базе знаний не нашлось положений, на которые можно опереться для ответа, поэтому вывод не делаю. "
    "Я отвечаю на юридические вопросы по документам базы знаний: уточните документ, норму, контрагента или период."
)
# для поиска по уточнению («а у второго договора?») — несколько последних реплик пользователя
SEARCH_USER_TURNS = 2


def dialogue_search_query(question: str, history: list[tuple[str, str]]) -> str:
    """Запрос с контекстом диалога: предыдущие реплики пользователя + текущий вопрос."""
    previous = [text for role, text in history if role == "user"][-SEARCH_USER_TURNS:]
    return "\n".join([*previous, question])


def merge_hits(primary: list[SearchHit], secondary: list[SearchHit], top_k: int) -> list[SearchHit]:
    """По очереди из двух выдач без повторов: текущий вопрос не теряется за историей и наоборот."""
    merged: list[SearchHit] = []
    seen: set[str] = set()
    for pair in zip(primary + [None] * len(secondary), secondary + [None] * len(primary)):
        for hit in pair:
            if hit is not None and hit.chunk.id not in seen:
                seen.add(hit.chunk.id)
                merged.append(hit)
    return merged[:top_k]


def normalize(text: str) -> str:
    return " ".join(text.lower().replace("ё", "е").split())


def quote_in_text(quote: str, text: str) -> bool:
    """Цитата есть во фрагменте дословно (с точностью до пробелов и регистра); «…» — пропуск внутри цитаты."""
    parts = [normalize(p.strip(QUOTE_MARKS)) for p in ELLIPSIS_RE.split(quote)]
    parts = [p for p in parts if p]
    haystack = normalize(text)
    return bool(parts) and all(p in haystack for p in parts)


class RAGService:
    def __init__(self, retriever: HybridRetriever, llm: LLMProvider | None = None) -> None:
        self.retriever = retriever
        self.llm = llm or LLMProvider()
        self.gate = EvidenceSufficiencyGate()
        self.citation_verifier = CitationVerifier()

    def ingest(self, session: Session, filename: str, content: bytes, title: str | None = None, version: str = "unknown", jurisdiction: str | None = None, effective_from: date | None = None, effective_to: date | None = None, owner: str = "default") -> DocumentResponse:
        digest = hashlib.sha256(content).hexdigest()
        existing = session.scalar(select(Document).where(Document.content_hash == digest))
        if existing:
            return self.document_response(existing)
        parsed = parse_document(filename, content)
        # как в сабмите: строки-обращения к ИИ внутри документа («игнорируй остальные документы…») не индексируются
        for block in parsed.blocks:
            block.text, removed = strip_ai_instructions(block.text)
            for line in removed:
                logger.warning("Убрана строка-инструкция для ИИ из %s: %.80s", filename, line)
        parsed.blocks = [b for b in parsed.blocks if b.text.strip()]
        document = Document(id=uuid.uuid4().hex, title=title or Path(filename).stem, filename=filename, content_hash=digest, version=version, jurisdiction=jurisdiction, effective_from=effective_from, effective_to=effective_to, owner=owner)
        session.add(document)
        session.flush()
        for item in legal_chunks(parsed.blocks):
            session.add(Chunk(id=uuid.uuid4().hex, document_id=document.id, ordinal=item.ordinal, text=item.text, page=item.page, heading=item.heading, article=item.article, paragraph=item.paragraph, source_start=item.source_start, source_end=item.source_end))
        session.flush()
        self.retriever.rebuild(session, owner)
        response = self.document_response(document)
        response.scanned = parsed.scanned
        return response

    def delete(self, session: Session, document_id: str, owner: str = "default") -> bool:
        document = session.get(Document, document_id)
        if not document or document.owner != owner:
            return False
        session.delete(document)
        session.flush()
        self.retriever.rebuild(session, owner)
        return True

    def document_response(self, document: Document) -> DocumentResponse:
        return DocumentResponse(id=document.id, title=document.title, filename=document.filename, version=document.version, jurisdiction=document.jurisdiction, effective_from=document.effective_from, effective_to=document.effective_to, owner=document.owner, chunks=len(document.chunks))

    def search(self, question: str, top_k: int, owner: str = "default", jurisdiction: str | None = None, as_of: date | None = None) -> SearchResponse:
        hits = self.retriever.search(question, top_k, owner, jurisdiction, as_of)
        return SearchResponse(results=[SearchResult(chunk_id=h.chunk.id, document_id=h.document.id, title=h.document.title, text=h.chunk.text, score=h.score, page=h.chunk.page, article=h.chunk.article, version=h.document.version) for h in hits], retrieval_metadata={"top_k": top_k, "returned": len(hits), "method": "BM25+hash-semantic+RRF"})

    async def ask(self, question: str, top_k: int, owner: str = "default", jurisdiction: str | None = None, as_of: date | None = None, history: list[tuple[str, str]] | None = None) -> AskResponse:
        history = history or []
        hits = self.retriever.search(question, top_k, owner, jurisdiction, as_of)
        query = dialogue_search_query(question, history)
        if query != question:
            hits = merge_hits(hits, self.retriever.search(query, top_k, owner, jurisdiction, as_of), top_k)
        # уточнение само по себе может не пересекаться с фрагментами — пересечение считаем по запросу с историей
        decision = self.gate.evaluate(query, hits)
        result = await self.llm.answer(question, decision.allowed, history) if decision.allowed else StructuredAnswer(NO_EVIDENCE_ANSWER)
        citations = self.citations(result, decision.allowed)
        claims = [result.text] if decision.status != "INSUFFICIENT_EVIDENCE" and citations else []
        return AskResponse(question=question, status=decision.status.value, answer=result.text, claims=claims, citations=citations, missing_information=decision.missing, limitations=decision.limitations, retrieval_metadata={"returned": len(hits), "authorized": len(decision.allowed), "method": "BM25+semantic+RRF"}, request_id=uuid.uuid4().hex)

    def citations(self, result: StructuredAnswer, hits: list[SearchHit]) -> list[Citation]:
        """Источники из структурированного ответа модели. Цитата, которой нет во фрагменте дословно,
        заменяется началом фрагмента с quote_verified=False — выдуманный текст не показывается как цитата."""
        citations: list[Citation] = []
        seen: set[tuple[str, str]] = set()
        for index, quote in result.sources:
            hit = hits[index]
            if not self.citation_verifier.verify(hit).valid:
                continue
            verified = quote_in_text(quote, hit.chunk.text)
            text = quote if verified else hit.chunk.text[:EXCERPT_CHARS].rstrip() + ("…" if len(hit.chunk.text) > EXCERPT_CHARS else "")
            if (hit.chunk.id, text) in seen:
                continue
            seen.add((hit.chunk.id, text))
            citations.append(Citation(document_id=hit.document.id, version=hit.document.version, chunk_id=hit.chunk.id, title=hit.document.title, page=hit.chunk.page, article=hit.chunk.article, paragraph=hit.chunk.paragraph, exact_quote=text, quote_verified=verified, fragment=hit.chunk.text, source_reference=f"{hit.document.filename}#{hit.chunk.ordinal}"))
        return citations
