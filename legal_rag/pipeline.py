"""Пайплайн: база знаний -> индекс -> (поиск, [реранк], контекст, генерация) на каждый вопрос."""

from __future__ import annotations

import re
import sys
import threading
from collections import Counter
from pathlib import Path

from .chunking import chunk_documents, chunk_search_text
from .config import Settings
from .kb import load_documents
from .llm import LLMClient, LLMError
from .prompting import FALLBACK_ANSWER, build_catalog, build_context, build_messages, extractive_answer
from .retrieval import Hit, HybridRetriever

MAX_ANSWER_CHARS = 10_000
MARKDOWN_RE = re.compile(r"(\*\*|__|^#+\s*|^\s*[-*•]\s+)", re.M)


def clean_answer(text: str) -> str:
    """Одна строка без Markdown, в пределах лимита платформы."""
    text = MARKDOWN_RE.sub("", text)
    text = " ".join(text.split())
    if len(text) > MAX_ANSWER_CHARS:
        text = text[: MAX_ANSWER_CHARS - 1].rsplit(" ", 1)[0] + "…"
    return text or FALLBACK_ANSWER


class RAGPipeline:
    def __init__(self, settings: Settings, client: LLMClient) -> None:
        self.settings = settings
        self.client = client
        self.retriever: HybridRetriever | None = None
        self.catalog = ""  # перечень всех документов базы для промпта (RAG_CATALOG)
        self.outcomes: Counter[str] = Counter()  # как получен ответ: full / small / extractive / empty
        self._lock = threading.Lock()

    def _count(self, outcome: str) -> None:
        with self._lock:
            self.outcomes[outcome] += 1

    def build(self, kb_path: Path) -> None:
        docs = load_documents(kb_path)
        chunks = chunk_documents(docs)
        embed = None
        if self.settings.use_embeddings:
            embed = lambda texts: self.client.embed(texts, self.settings.emb_model)  # noqa: E731
        self.retriever = HybridRetriever(chunks, docs, embed=embed)
        self.catalog = build_catalog(docs) if self.settings.catalog else ""
        print(
            f"База знаний: {len(docs)} документов, {len(chunks)} фрагментов, "
            f"плотный поиск: {'да' if self.retriever.dense_enabled else 'нет'}",
            flush=True,
        )

    def retrieve(self, question: str) -> list[Hit]:
        assert self.retriever is not None, "сначала build()"
        hits = self.retriever.search(question, self.settings.top_k)
        if self.settings.rerank and len(hits) > 1:
            docs = self.retriever.docs
            texts = [chunk_search_text(h.chunk, docs[h.chunk.doc_id]) for h in hits]
            try:
                ranked = self.client.rerank(question, texts, self.settings.reranker_model, self.settings.rerank_top_n)
                if ranked:
                    hits = [hits[i] for i, _ in ranked]
            except LLMError as exc:
                print(f"Реранкер недоступен ({exc}); порядок RRF", file=sys.stderr)
        return hits

    def context(self, hits: list[Hit]) -> str:
        assert self.retriever is not None
        s = self.settings
        return build_context(
            hits,
            self.retriever.docs,
            s.context_mode,
            s.full_doc_max_chars,
            s.context_max_chars,
            s.meta_headers,
            corporate_full=s.corporate_full,
            corporate_max_chars=s.corporate_max_chars,
        )

    def answer(self, question: str) -> str:
        """Цепочка: полный контекст -> короткий контекст с запасом токенов -> цитата без модели."""
        hits = self.retrieve(question)
        if not hits:
            self._count("empty")
            return FALLBACK_ANSWER
        s = self.settings
        assert self.retriever is not None
        attempts = [
            ("full", self.context(hits), s.max_tokens),
            # меньше входных токенов (лимиты/тайм-ауты прокси) и больше выходных (рассуждения модели)
            (
                "small",
                build_context(hits[:4], self.retriever.docs, "chunks", 0, s.fallback_context_chars, s.meta_headers),
                max(2 * s.max_tokens, 2048),
            ),
        ]
        for name, context, max_tokens in attempts:
            try:
                answer = self.client.chat(build_messages(question, context, catalog=self.catalog, sources_line=s.sources_line), s.model, s.temperature, max_tokens)
                self._count(name)
                return clean_answer(answer)
            except LLMError as exc:
                print(f"Генерация ({name}, {len(context)} символов) не удалась: {exc}", file=sys.stderr, flush=True)
        self._count("extractive")
        return clean_answer(extractive_answer(question, hits, self.retriever.docs))

    def answer_without_llm(self, question: str) -> str:
        """Когда бюджет времени исчерпан: только поиск и цитата, без запросов к модели."""
        hits = self.retrieve(question)
        self._count("extractive" if hits else "empty")
        assert self.retriever is not None
        return clean_answer(extractive_answer(question, hits, self.retriever.docs))
