"""Пайплайн: база знаний -> индекс -> (поиск, [реранк], контекст, генерация) на каждый вопрос."""

from __future__ import annotations

import re
import sys
from pathlib import Path

from .chunking import chunk_documents, chunk_search_text
from .config import Settings
from .kb import load_documents
from .llm import LLMClient, LLMError
from .prompting import FALLBACK_ANSWER, build_context, build_messages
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

    def build(self, kb_path: Path) -> None:
        docs = load_documents(kb_path)
        chunks = chunk_documents(docs)
        embed = None
        if self.settings.use_embeddings:
            embed = lambda texts: self.client.embed(texts, self.settings.emb_model)  # noqa: E731
        self.retriever = HybridRetriever(chunks, docs, embed=embed)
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
        return build_context(hits, self.retriever.docs, s.context_mode, s.full_doc_max_chars, s.context_max_chars)

    def answer(self, question: str) -> str:
        hits = self.retrieve(question)
        if not hits:
            return FALLBACK_ANSWER
        messages = build_messages(question, self.context(hits))
        s = self.settings
        return clean_answer(self.client.chat(messages, s.model, s.temperature, s.max_tokens))
