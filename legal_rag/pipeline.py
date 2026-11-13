"""Пайплайн: база знаний -> индекс -> (поиск, [реранк], контекст, генерация) на каждый вопрос."""

from __future__ import annotations

import re
import sys
import threading
import time
from collections import Counter
from pathlib import Path

from .chunking import chunk_documents, rerank_pieces
from .config import Settings
from .kb import load_documents
from .llm import LLMClient, LLMError
from .metadata import related_documents
from .prompting import FALLBACK_ANSWER, build_catalog, build_context, build_messages, extractive_answer
from .retrieval import Hit, HybridRetriever
from .verification import build_revision_messages, build_verify_messages, parse_verdict

MAX_ANSWER_CHARS = 10_000
# ответы прокси, после которых этот идентификатор реранкера пробовать бессмысленно
PERMANENT_STATUS = {400, 401, 403, 404, 405, 422}
# столько сбоев реранкера подряд — и он отключается до конца прогона
MAX_RERANK_FAILURES = 3
MARKDOWN_RE = re.compile(r"(\*\*|__|^#+\s*|^\s*[-*•]\s+)", re.M)


def clean_answer(text: str) -> str:
    """Одна строка без Markdown, в пределах лимита платформы."""
    text = MARKDOWN_RE.sub("", text)
    text = " ".join(text.split())
    if len(text) > MAX_ANSWER_CHARS:
        text = text[: MAX_ANSWER_CHARS - 1].rsplit(" ", 1)[0] + "…"
    return text or FALLBACK_ANSWER


def select_hits(ranked: list[Hit], keep: int, per_doc: int = 0) -> list[Hit]:
    """keep лучших фрагментов, не больше per_doc от одного документа (0 — без лимита):
    длинная статья не вытесняет остальные документы. Порядок ranked сохраняется."""
    if not per_doc:
        return ranked[:keep]
    taken: Counter[int] = Counter()
    result = []
    for hit in ranked:
        if taken[hit.chunk.doc_id] < per_doc:
            taken[hit.chunk.doc_id] += 1
            result.append(hit)
            if len(result) == keep:
                break
    return result


class RAGPipeline:
    def __init__(self, settings: Settings, client: LLMClient) -> None:
        self.settings = settings
        self.client = client
        self.retriever: HybridRetriever | None = None
        self.catalog = ""  # перечень всех документов базы для промпта (RAG_CATALOG)
        self.related: dict[int, list[int]] = {}  # связанные документы компании (RAG_RELATED_DOCS)
        self.outcomes: Counter[str] = Counter()  # как получен ответ: full / small / extractive / empty
        self.rerank_stats: Counter[str] = Counter()  # ok / failed / skipped
        # проверка ответов: ok / fixed / revised_unchecked / unparsed / error / no_time
        self.verify_stats: Counter[str] = Counter()
        self.reranker_model = settings.reranker_model
        self.rerank_on = settings.rerank
        self._rerank_failures = 0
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
        self.retriever = HybridRetriever(chunks, docs, embed=embed, pool=max(50, self.settings.rerank_pool))
        self.catalog = build_catalog(docs) if self.settings.catalog else ""
        self.related = related_documents({d.doc_id: d.meta for d in docs}) if self.settings.related_docs else {}
        self._probe_reranker()
        print(
            f"База знаний: {len(docs)} документов, {len(chunks)} фрагментов, "
            f"плотный поиск: {'да' if self.retriever.dense_enabled else 'нет'}",
            flush=True,
        )

    def _probe_reranker(self) -> None:
        """Один пробный вызов на старте: выбирает идентификатор реранкера, который принимает прокси."""
        if not self.rerank_on:
            return
        s = self.settings
        candidates = [s.reranker_model] + [m.strip() for m in s.reranker_fallbacks.split(",") if m.strip()]
        for model in dict.fromkeys(candidates):
            try:
                self.client.rerank(
                    "срок оплаты по договору", ["Оплата в течение 30 дней.", "Арендная плата."], model, 1,
                    timeout=min(15.0, s.rerank_timeout), max_retries=0,
                )
            except LLMError as exc:
                if exc.status in PERMANENT_STATUS:
                    print(f"Реранкер {model}: прокси ответил {exc.status}, пробую следующий", file=sys.stderr, flush=True)
                    continue
                print(f"Реранкер {model}: проба не удалась ({exc}); оставляю, отключу при повторных сбоях", file=sys.stderr, flush=True)
            self.reranker_model = model
            print(f"Реранкер: {model}", flush=True)
            return
        self.rerank_on = False
        print("Реранкер недоступен ни под одним идентификатором: порядок RRF", file=sys.stderr, flush=True)

    def _rerank_stat(self, name: str) -> None:
        with self._lock:
            self.rerank_stats[name] += 1

    def _rerank(self, question: str, pool: list[Hit], keep: int) -> list[Hit]:
        """Широкий пул после RRF -> реранкер -> весь пул в новом порядке (keep — сколько просить у реранкера).
        Сбой — порядок RRF."""
        assert self.retriever is not None
        if not self.rerank_on or len(pool) < 2:
            self._rerank_stat("skipped")
            return pool
        docs = self.retriever.docs
        texts: list[str] = []
        owner: list[int] = []  # кусок -> индекс фрагмента в пуле
        for i, hit in enumerate(pool):
            pieces = rerank_pieces(hit.chunk, docs[hit.chunk.doc_id], self.settings.rerank_piece_chars)
            texts += pieces
            owner += [i] * len(pieces)
        if len(texts) > len(pool):
            keep = len(texts)  # оценка фрагмента — лучший из его кусков: нужны все
        try:
            ranked = self.client.rerank(
                question, texts, self.reranker_model, keep, timeout=self.settings.rerank_timeout, max_retries=1
            )
        except LLMError as exc:
            self._rerank_stat("failed")
            with self._lock:
                self._rerank_failures += 1
                if exc.status in PERMANENT_STATUS or self._rerank_failures >= MAX_RERANK_FAILURES:
                    self.rerank_on = False
                    print(f"Реранкер отключён до конца прогона ({exc}); порядок RRF", file=sys.stderr, flush=True)
            return pool
        with self._lock:
            self._rerank_failures = 0
        if not ranked:
            self._rerank_stat("failed")
            return pool
        self._rerank_stat("ok")
        order = list(dict.fromkeys(owner[i] for i, _ in ranked if 0 <= i < len(texts)))
        order += [i for i in range(len(pool)) if i not in order]  # реранкер вернул меньше, чем просили: добираем по RRF
        return [pool[i] for i in order]

    def retrieve(self, question: str) -> list[Hit]:
        assert self.retriever is not None, "сначала build()"
        s = self.settings
        cap = s.max_chunks_per_doc
        if not s.rerank:
            # с лимитом на документ берём выдачу шире, чтобы было чем заменить отсеянное
            ranked = self.retriever.search(question, s.top_k * 4 if cap else s.top_k)
            return select_hits(ranked, s.top_k, cap)
        pool = self.retriever.search(question, max(s.rerank_pool, s.rerank_top_n))
        # у реранкера просим с запасом: часть лучших может отсеять лимит на документ
        ranked = self._rerank(question, pool, len(pool) if cap else s.rerank_top_n)
        return select_hits(ranked, s.rerank_top_n, cap)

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
            related=self.related,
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
            messages = build_messages(question, context, catalog=self.catalog)
            try:
                answer = self.client.chat(messages, s.model, s.temperature, max_tokens)
            except LLMError as exc:
                print(f"Генерация ({name}, {len(context)} символов) не удалась: {exc}", file=sys.stderr, flush=True)
                continue
            self._count(name)
            if s.verify:
                answer = self.verify_and_revise(question, context, messages, answer, max_tokens)
            return clean_answer(answer)
        self._count("extractive")
        return clean_answer(extractive_answer(question, hits, self.retriever.docs))

    def _verify_stat(self, name: str) -> None:
        with self._lock:
            self.verify_stats[name] += 1

    def _time_for_verify(self) -> bool:
        """Новые шаги проверки не начинаем, если до дедлайна прогона меньше RAG_VERIFY_RESERVE_SEC."""
        deadline = getattr(self.client, "deadline", None)
        return deadline is None or time.monotonic() < deadline - self.settings.verify_reserve_sec

    def verify_and_revise(self, question: str, context: str, messages: list[dict], answer: str, max_tokens: int) -> str:
        """Проверка -> доработка по замечаниям, не больше RAG_VERIFY_MAX_REVISIONS раз.
        Последняя доработка отдаётся без проверки. Любой сбой — отдаём текущий ответ."""
        s = self.settings
        for revision in range(s.verify_max_revisions):
            if not self._time_for_verify():
                self._verify_stat("no_time")
                return answer
            effort = s.verify_reasoning_effort
            extra = {"reasoning_effort": effort} if effort and effort != "default" else None
            try:
                raw = self.client.chat(
                    build_verify_messages(question, context, answer, self.catalog),
                    s.model, s.temperature, s.verify_max_tokens, extra=extra,
                )
            except LLMError as exc:
                print(f"Проверка ответа не удалась: {exc}", file=sys.stderr, flush=True)
                self._verify_stat("error")
                return answer
            verdict = parse_verdict(raw)
            if verdict is None:
                self._verify_stat("unparsed")
                return answer
            ok, issues = verdict
            if ok:
                self._verify_stat("ok" if revision == 0 else "fixed")
                return answer
            try:
                answer = self.client.chat(
                    build_revision_messages(messages, answer, issues), s.model, s.temperature, max_tokens
                )
            except LLMError as exc:
                print(f"Доработка ответа не удалась: {exc}", file=sys.stderr, flush=True)
                self._verify_stat("error")
                return answer
        self._verify_stat("revised_unchecked")
        return answer

    def answer_without_llm(self, question: str) -> str:
        """Когда бюджет времени исчерпан: только поиск и цитата, без запросов к модели и реранкеру."""
        assert self.retriever is not None, "сначала build()"
        hits = self.retriever.search(question, self.settings.top_k)
        self._count("extractive" if hits else "empty")
        assert self.retriever is not None
        return clean_answer(extractive_answer(question, hits, self.retriever.docs))
