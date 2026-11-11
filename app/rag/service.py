from __future__ import annotations

import hashlib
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
from app.llm.provider import LLMProvider
from app.verification.citations import CitationVerifier
from app.verification.evidence import EvidenceSufficiencyGate

CITED_ID_RE = re.compile(r"\[([0-9a-f]{8,64})\]")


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

    async def ask(self, question: str, top_k: int, owner: str = "default", jurisdiction: str | None = None, as_of: date | None = None) -> AskResponse:
        hits = self.retriever.search(question, top_k, owner, jurisdiction, as_of)
        decision = self.gate.evaluate(question, hits)
        answer = await self.llm.answer(question, decision.allowed) if decision.allowed else "Недостаточно доступных доказательств для надежного юридического вывода."
        citations = []
        for hit in self.cited_hits(answer, decision.allowed):
            if self.citation_verifier.verify(hit).valid:
                citations.append(Citation(document_id=hit.document.id, version=hit.document.version, chunk_id=hit.chunk.id, title=hit.document.title, page=hit.chunk.page, article=hit.chunk.article, paragraph=hit.chunk.paragraph, exact_quote=hit.chunk.text, source_reference=f"{hit.document.filename}#{hit.chunk.ordinal}"))
        claims = [answer] if decision.status != "INSUFFICIENT_EVIDENCE" and citations else []
        return AskResponse(question=question, status=decision.status.value, answer=answer, claims=claims, citations=citations, missing_information=decision.missing, limitations=decision.limitations, retrieval_metadata={"returned": len(hits), "authorized": len(decision.allowed), "method": "BM25+semantic+RRF"}, request_id=uuid.uuid4().hex)

    @staticmethod
    def cited_hits(answer: str, hits: list[SearchHit]) -> list[SearchHit]:
        """Фрагменты, на которые модель сослалась как [chunk_id]; без ссылок (офлайн-режим) — все допущенные."""
        cited = set(CITED_ID_RE.findall(answer))
        referenced = [h for h in hits if h.chunk.id in cited]
        return referenced or hits
