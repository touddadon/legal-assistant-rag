from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sqlalchemy.orm import Session

from app.core.config import settings
from app.models.entities import Chunk, Document
from app.retrieval.embeddings import HashEmbeddingProvider
from app.storage.db import get_chunks

try:
    import faiss
except ImportError:  # pragma: no cover
    faiss = None

try:
    from rank_bm25 import BM25Okapi
except ImportError:  # pragma: no cover
    BM25Okapi = None


@dataclass
class SearchHit:
    chunk: Chunk
    document: Document
    score: float
    lexical_score: float = 0.0
    semantic_score: float = 0.0


def tokens(text: str) -> list[str]:
    return re.findall(r"[\wА-Яа-я]+", text.lower())


class HybridRetriever:
    def __init__(self, embedding_provider: HashEmbeddingProvider | None = None) -> None:
        self.embedding_provider = embedding_provider or HashEmbeddingProvider(settings.embedding_dim)
        self._chunks: list[Chunk] = []
        self._documents: dict[str, Document] = {}
        self._vectors = np.empty((0, self.embedding_provider.dimension), dtype="float32")
        self._faiss_index = None
        self._bm25 = None

    def rebuild(self, session: Session, owner: str = "default") -> None:
        self._chunks = get_chunks(session, owner)
        self._documents = {c.document_id: c.document for c in self._chunks}
        self._vectors = self.embedding_provider.embed([c.text for c in self._chunks]) if self._chunks else np.empty((0, self.embedding_provider.dimension), dtype="float32")
        self._faiss_index = faiss.IndexFlatIP(self.embedding_provider.dimension) if faiss else None
        if self._faiss_index is not None and len(self._vectors):
            self._faiss_index.add(self._vectors)
        self._bm25 = BM25Okapi([tokens(c.text) for c in self._chunks]) if BM25Okapi and self._chunks else None
        self._persist(owner)

    def _persist(self, owner: str) -> None:
        settings.index_dir.mkdir(parents=True, exist_ok=True)
        key = re.sub(r"[^A-Za-z0-9_.-]", "_", owner)
        np.save(settings.index_dir / f"{key}.npy", self._vectors)
        (settings.index_dir / f"{key}.json").write_text(json.dumps([c.id for c in self._chunks]), encoding="utf-8")

    def search(self, query: str, top_k: int = 8, owner: str = "default", jurisdiction: str | None = None, as_of=None) -> list[SearchHit]:
        if not self._chunks:
            return []
        q_tokens = tokens(query)
        lexical = self._bm25.get_scores(q_tokens) if self._bm25 else np.array([sum(t in tokens(c.text) for t in q_tokens) for c in self._chunks], dtype=float)
        q_vector = self.embedding_provider.embed([query])[0]
        if self._faiss_index is not None:
            semantic = np.zeros(len(self._chunks), dtype=float)
            distances, indices = self._faiss_index.search(q_vector.reshape(1, -1), len(self._chunks))
            for distance, idx in zip(distances[0], indices[0]):
                if idx >= 0:
                    semantic[idx] = distance
        else:
            semantic = self._vectors @ q_vector
        lexical_order = np.argsort(-lexical)
        semantic_order = np.argsort(-semantic)
        rrf: dict[int, float] = {}
        for rank, idx in enumerate(lexical_order[: max(top_k * 3, 20)]):
            rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1 / (60 + rank + 1)
        for rank, idx in enumerate(semantic_order[: max(top_k * 3, 20)]):
            rrf[int(idx)] = rrf.get(int(idx), 0.0) + 1 / (60 + rank + 1)
        hits = []
        for idx in sorted(rrf, key=rrf.get, reverse=True):
            chunk = self._chunks[idx]
            document = self._documents[chunk.document_id]
            if jurisdiction and document.jurisdiction != jurisdiction:
                continue
            if as_of and (document.effective_from and document.effective_from > as_of or document.effective_to and document.effective_to < as_of):
                continue
            hits.append(SearchHit(chunk, document, rrf[idx], float(lexical[idx]), float(semantic[idx])))
            if len(hits) >= top_k:
                break
        return hits
