"""Гибридный поиск: BM25 + FAISS (эмбеддинги через API) + Reciprocal Rank Fusion."""

from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from typing import Callable

import numpy as np

from .chunking import Chunk, chunk_search_text
from .kb import KBDocument

try:
    import faiss
except ImportError:  # pragma: no cover - faiss есть в requirements, но поиск работает и без него
    faiss = None
from rank_bm25 import BM25Okapi

Embedder = Callable[[list[str]], np.ndarray]

WORD_RE = re.compile(r"[0-9a-zа-я]+")
STOPWORDS = set(
    "а без более бы был была были было быть в вам вас весь во вот все всех вы где да даже для до его ее если есть еще же за "
    "здесь и из или им их к как ко когда кто ли либо мне может мы на над надо наш не него нее нет ни них но ну о об однако "
    "он она они оно от по под при про с со так также такой там те тем то того тоже той только том ты у уже хотя чего чей "
    "чем что чтобы чье чья эта эти это я ли нам нас нужно можно ли".split()
)


def tokenize(text: str, stem_len: int = 6) -> list[str]:
    """Грубый стемминг для русского: обрезаем слова до `stem_len` символов, числа не трогаем."""
    result = []
    for word in WORD_RE.findall(text.lower().replace("ё", "е")):
        if word in STOPWORDS:
            continue
        if stem_len and not word.isdigit() and len(word) > stem_len:
            word = word[:stem_len]
        result.append(word)
    return result


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    dense_rank: int | None = None


class HybridRetriever:
    def __init__(
        self,
        chunks: list[Chunk],
        docs: list[KBDocument],
        embed: Embedder | None = None,
        pool: int = 50,
        rrf_k: int = 60,
        batch_size: int = 32,
    ) -> None:
        self.chunks = chunks
        self.docs = {d.doc_id: d for d in docs}
        self.embed = embed
        self.pool = pool
        self.rrf_k = rrf_k
        texts = [chunk_search_text(c, self.docs[c.doc_id]) for c in chunks]
        self.bm25 = BM25Okapi([tokenize(t) or ["_"] for t in texts])
        self.vectors: np.ndarray | None = None
        self.index = None
        if embed is not None:
            try:
                parts = [embed(texts[i : i + batch_size]) for i in range(0, len(texts), batch_size)]
                self.vectors = normalize(np.vstack(parts).astype("float32"))
                if faiss is not None:
                    self.index = faiss.IndexFlatIP(self.vectors.shape[1])
                    self.index.add(self.vectors)
            except Exception as exc:  # без эмбеддингов работаем на одном BM25
                print(f"Эмбеддинги базы недоступны ({type(exc).__name__}: {exc}); только BM25", file=sys.stderr)
                self.vectors = None

    @property
    def dense_enabled(self) -> bool:
        return self.vectors is not None

    def bm25_ranking(self, query: str) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query) or ["_"])
        order = np.argsort(-scores, kind="stable")[: self.pool]
        # != 0, а не > 0: в маленькой базе idf частых слов у BM25Okapi отрицательный
        return [int(i) for i in order if scores[i] != 0]

    def dense_ranking(self, query: str) -> list[int]:
        if self.vectors is None or self.embed is None:
            return []
        try:
            q = normalize(np.asarray(self.embed([query]), dtype="float32"))
        except Exception as exc:
            print(f"Эмбеддинг запроса недоступен ({type(exc).__name__}); только BM25", file=sys.stderr)
            return []
        k = min(self.pool, len(self.chunks))
        if self.index is not None:
            _, idx = self.index.search(q, k)
            return [int(i) for i in idx[0] if i >= 0]
        return [int(i) for i in np.argsort(-(self.vectors @ q[0]))[:k]]

    def search(self, query: str, top_k: int = 8) -> list[Hit]:
        return self.search_weighted([(query, 1.0)], top_k)

    def search_weighted(self, queries: list[tuple[str, float]], top_k: int = 8) -> list[Hit]:
        """RRF по BM25 и плотному поиску для нескольких запросов: вклад запроса умножается на его вес."""
        fused: dict[int, Hit] = {}
        for query, weight in queries:
            for name, ranking in (("bm25_rank", self.bm25_ranking(query)), ("dense_rank", self.dense_ranking(query))):
                for rank, idx in enumerate(ranking):
                    hit = fused.setdefault(idx, Hit(self.chunks[idx], 0.0))
                    hit.score += weight / (self.rrf_k + rank + 1)
                    best = getattr(hit, name)
                    if best is None or rank < best:
                        setattr(hit, name, rank)
        return sorted(fused.values(), key=lambda h: -h.score)[:top_k]


def normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return matrix / norms
