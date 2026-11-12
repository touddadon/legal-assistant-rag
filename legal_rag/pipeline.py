"""Пайплайн: база знаний -> индекс -> (план запросов, поиск, реранк, контекст, генерация, проверка) на каждый вопрос."""

from __future__ import annotations

import re
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from .chunking import chunk_documents, chunk_search_text
from .config import Settings
from .kb import load_documents
from .llm import LLMClient, LLMError
from .metadata import CORPORATE
from .planner import Plan, heuristic_plan, parse_plan, planner_messages
from .prompting import (
    FALLBACK_ANSWER,
    SYSTEM_PROMPT,
    build_catalog,
    build_context,
    build_full_kb,
    build_messages,
    extractive_answer,
)
from .retrieval import Hit, HybridRetriever
from .security import (
    LEAK_REFUSAL,
    RETRY_NOTES,
    ROLE_REFUSAL,
    detect_signals,
    prompt_fragments,
    review_answer,
    sanitize_document,
)

MAX_ANSWER_CHARS = 10_000
MARKDOWN_RE = re.compile(r"(\*\*|__|^#+\s*|^\s*[-*•]\s+)", re.M)
# Прокси так отвечает, когда не знает модель или маршрут: повторять бессмысленно, шаг отключается.
PERMANENT_STATUS = {400, 401, 403, 404, 405, 422}
MAX_OPTIONAL_FAILURES = 3  # подряд; после этого необязательный шаг (планировщик, реранкер) выключается
HEADER_CHARS = 200  # запас на заголовок блока при оценке «все документы компании помещаются»


def clean_answer(text: str) -> str:
    """Одна строка без Markdown, в пределах лимита платформы."""
    text = MARKDOWN_RE.sub("", text)
    text = " ".join(text.split())
    if len(text) > MAX_ANSWER_CHARS:
        text = text[: MAX_ANSWER_CHARS - 1].rsplit(" ", 1)[0] + "…"
    return text or FALLBACK_ANSWER


@dataclass
class Retrieved:
    hits: list[Hit]  # фрагменты для основного контекста (после реранка; только нормы, если договоры идут целиком)
    all_hits: list[Hit]  # top_k по всей базе: запасной короткий контекст и цитата без модели
    doc_order: list[int] | None  # порядок блоков контекста; None — по порядку hits
    plan: Plan


class RAGPipeline:
    def __init__(self, settings: Settings, client: LLMClient) -> None:
        self.settings = settings
        self.client = client
        self.retriever: HybridRetriever | None = None
        self.catalog = ""  # перечень всех документов базы для промпта (RAG_CATALOG)
        self.outcomes: Counter[str] = Counter()  # как получен ответ: full / small / extractive / empty
        self.events: Counter[str] = Counter()  # что происходило по пути: планировщик, реранкер, защита
        self._lock = threading.Lock()
        self.law_chunks: set[int] | None = None  # номера фрагментов норм, если поиск ограничен нормами
        self.reranker_model = settings.reranker_model
        self.rerank_on = settings.rerank
        self.planner_on = settings.multiquery
        self._failures: Counter[str] = Counter()
        self._leak_fragments = prompt_fragments(SYSTEM_PROMPT)
        self._run: tuple[float, float, int] | None = None  # (начало ответов, дедлайн, всего вопросов)
        self._level = 0  # 0 — всё включено, 1 — без планировщика, 2 — ещё без реранкера и повторов

    # --- служебное ---------------------------------------------------------------------

    def _count(self, outcome: str) -> None:
        with self._lock:
            self.outcomes[outcome] += 1

    def _event(self, name: str, amount: int = 1) -> None:
        with self._lock:
            self.events[name] += amount

    def _optional_failed(self, step: str, exc: Exception) -> bool:
        """Учитывает сбой необязательного шага; True — шаг пора выключить до конца прогона."""
        with self._lock:
            self._failures[step] += 1
            permanent = getattr(exc, "status", None) in PERMANENT_STATUS
            return permanent or self._failures[step] >= MAX_OPTIONAL_FAILURES

    def _optional_ok(self, step: str) -> None:
        with self._lock:
            self._failures[step] = 0

    def start_run(self, total: int, deadline: float) -> None:
        """Сообщает пайплайну объём прогона, чтобы при нехватке времени отключать необязательные шаги."""
        self._run = (time.monotonic(), deadline, total)

    def _degrade(self) -> int:
        """0 — успеваем; 1 — прогноз впритык, без планировщика; 2 — не успеваем, без реранкера и повторов."""
        if not self.settings.adaptive or self._run is None:
            return 0
        started, deadline, total = self._run
        with self._lock:
            done = sum(self.outcomes.values())
        if done < min(8, total) or deadline <= started:
            return self._level
        projected = (time.monotonic() - started) / done * total / (deadline - started)
        level = 2 if projected > 1.0 else 1 if projected > 0.85 else 0
        if level > self._level:  # только вниз: возврат шагов посреди прогона снова сорвал бы прогноз
            self._level = level
            off = "планировщик" if level == 1 else "планировщик, реранкер и повтор после проверки ответа"
            print(f"Прогноз времени {projected:.0%} бюджета после {done}/{total} ответов: отключаю {off}", file=sys.stderr, flush=True)
        return self._level

    # --- построение индекса ------------------------------------------------------------

    def build(self, kb_path: Path) -> None:
        docs = load_documents(kb_path)
        if self.settings.sanitize_docs:
            for doc in docs:
                doc.text, removed = sanitize_document(doc.text)
                if removed:
                    self._event("sanitized_lines", len(removed))
                    print(f"Из документа «{doc.title}» вырезано строк с инструкциями для ИИ: {len(removed)}", flush=True)
        chunks = chunk_documents(docs)
        embed = None
        if self.settings.use_embeddings:
            embed = lambda texts: self.client.embed(texts, self.settings.emb_model)  # noqa: E731
        self.retriever = HybridRetriever(chunks, docs, embed=embed)
        self.catalog = build_catalog(docs) if self.settings.catalog else ""
        self._setup_law_only()
        self._probe_reranker()
        corporate_chars = sum(len(d.text) for d in docs if d.meta.category == CORPORATE)
        print(
            f"База знаний: {len(docs)} документов ({sum(len(d.text) for d in docs)} символов, из них документы компании — "
            f"{corporate_chars}), {len(chunks)} фрагментов, плотный поиск: {'да' if self.retriever.dense_enabled else 'нет'}, "
            f"поиск только по нормам: {'да' if self.law_chunks is not None else 'нет'}, "
            f"реранкер: {self.reranker_model if self.rerank_on else 'нет'}",
            flush=True,
        )

    def _setup_law_only(self) -> None:
        """Если все документы компании гарантированно помещаются в свой бюджет, искать фрагменты имеет смысл
        только среди норм: иначе куски договоров, которые и так целиком в контексте, вытесняют нормы из top-k."""
        assert self.retriever is not None
        s = self.settings
        self.law_chunks = None
        if not (s.law_only_search and s.corporate_full) or s.full_kb:
            return
        docs = self.retriever.docs
        corporate = [d for d in docs.values() if d.meta.category == CORPORATE]
        fits = sum(len(d.text) + HEADER_CHARS for d in corporate) <= s.corporate_max_chars
        law = {i for i, c in enumerate(self.retriever.chunks) if docs[c.doc_id].meta.category != CORPORATE}
        if corporate and fits and law:
            self.law_chunks = law

    def _probe_reranker(self) -> None:
        """Один пробный вызов на старте: выбирает идентификатор реранкера, который принимает прокси."""
        if not self.rerank_on:
            return
        candidates = [self.settings.reranker_model] + [m.strip() for m in self.settings.reranker_fallbacks.split(",") if m.strip()]
        for model in dict.fromkeys(candidates):
            try:
                self.client.rerank(
                    "срок оплаты по договору", ["Оплата в течение 30 дней.", "Арендная плата."], model, 1,
                    timeout=min(15.0, self.settings.rerank_timeout), max_retries=0,
                )
            except LLMError as exc:
                if exc.status in PERMANENT_STATUS:
                    print(f"Реранкер {model}: прокси ответил {exc.status}, пробую следующий", file=sys.stderr, flush=True)
                    continue
                print(f"Реранкер {model}: проба не удалась ({exc}); оставляю, отключу при повторных сбоях", file=sys.stderr, flush=True)
            self.reranker_model = model
            return
        self.rerank_on = False
        print("Реранкер недоступен ни под одним идентификатором: работаю на порядке RRF", file=sys.stderr, flush=True)

    # --- поиск -------------------------------------------------------------------------

    def plan(self, question: str, use_llm: bool = True) -> Plan:
        """Самостоятельный вопрос и поисковые запросы. Сбой планировщика никогда не срывает ответ."""
        s = self.settings
        if not s.multiquery:  # абляция: один запрос — вопрос как есть, как до появления планировщика
            return Plan(question.strip(), [question])
        fallback = heuristic_plan(question)
        if not (use_llm and self.planner_on and self._degrade() == 0):
            return fallback
        extra = {"reasoning_effort": s.planner_reasoning_effort} if s.planner_reasoning_effort else None
        try:
            raw = self.client.chat(
                planner_messages(question, self.catalog), s.model, s.temperature, s.planner_max_tokens,
                timeout=s.planner_timeout, max_retries=1, extra=extra,
            )
            plan = parse_plan(raw, question)
        except Exception as exc:  # noqa: BLE001 — сеть, формат JSON, что угодно: ищем по запасному плану
            self._event("planner_fallback")
            if isinstance(exc, LLMError) and self._optional_failed("planner", exc):
                self.planner_on = False
                print(f"Планировщик отключён до конца прогона ({exc})", file=sys.stderr, flush=True)
            return fallback
        self._optional_ok("planner")
        self._event("planner_llm")
        return plan

    def _rerank(self, query: str, hits: list[Hit], keep: int) -> list[Hit]:
        assert self.retriever is not None
        if not self.rerank_on or len(hits) < 2 or self._degrade() >= 2:
            return hits[:keep]
        docs = self.retriever.docs
        texts = [chunk_search_text(h.chunk, docs[h.chunk.doc_id]) for h in hits]
        try:
            ranked = self.client.rerank(
                query, texts, self.reranker_model, keep, timeout=self.settings.rerank_timeout, max_retries=1
            )
        except LLMError as exc:
            self._event("rerank_failed")
            if self._optional_failed("rerank", exc):
                self.rerank_on = False
                print(f"Реранкер отключён до конца прогона ({exc}); порядок RRF", file=sys.stderr, flush=True)
            return hits[:keep]
        self._optional_ok("rerank")
        if not ranked:
            return hits[:keep]
        self._event("rerank_ok")
        order = list(dict.fromkeys(i for i, _ in ranked if 0 <= i < len(hits)))
        order += [i for i in range(len(hits)) if i not in order]  # реранкер вернул меньше, чем просили: добираем по RRF
        return [hits[i] for i in order][:keep]

    def _retrieve(self, question: str, use_llm: bool = True) -> Retrieved:
        assert self.retriever is not None, "сначала build()"
        s = self.settings
        plan = self.plan(question, use_llm)
        rankings = self.retriever.rankings(plan.queries or [question])
        all_hits = self.retriever.fuse(rankings, s.top_k)
        use_rerank = use_llm and self.rerank_on
        pool = self.retriever.fuse(rankings, s.rerank_pool if use_rerank else s.top_k, self.law_chunks)
        hits = self._rerank(plan.standalone, pool, s.rerank_top_n) if use_rerank else pool[: s.top_k]
        return Retrieved(hits, all_hits, self._doc_order(hits, rankings), plan)

    def _doc_order(self, hits: list[Hit], rankings: list) -> list[int] | None:
        """Порядок блоков, когда фрагменты ищутся только среди норм: документы компании упорядочены по
        релевантности, и та группа (нормы или документы компании), чей фрагмент первый по RRF, идёт первой."""
        if self.law_chunks is None:
            return None
        assert self.retriever is not None
        docs = self.retriever.docs
        ranked = self.retriever.fuse(rankings, len(self.retriever.chunks))
        corporate = list(dict.fromkeys(h.chunk.doc_id for h in ranked if docs[h.chunk.doc_id].meta.category == CORPORATE))
        corporate += [i for i in sorted(docs) if docs[i].meta.category == CORPORATE and i not in corporate]  # группа не дробится
        law = list(dict.fromkeys(h.chunk.doc_id for h in hits))
        corporate_first = bool(ranked) and docs[ranked[0].chunk.doc_id].meta.category == CORPORATE
        return corporate + law if corporate_first else law + corporate

    def retrieve(self, question: str) -> list[Hit]:
        return self._retrieve(question).hits

    def context(self, hits: list[Hit], doc_order: list[int] | None = None) -> str:
        assert self.retriever is not None
        s = self.settings
        docs = self.retriever.docs
        if s.full_kb and sum(len(d.text) + HEADER_CHARS for d in docs.values()) <= s.full_kb_max_chars:
            return build_full_kb(docs, hits, s.meta_headers)
        return build_context(
            hits,
            docs,
            s.context_mode,
            s.full_doc_max_chars,
            s.context_max_chars,
            s.meta_headers,
            corporate_full=s.corporate_full,
            corporate_max_chars=s.corporate_max_chars,
            doc_order=doc_order,
        )

    # --- генерация и проверка ----------------------------------------------------------

    def _generate(self, question: str, context: str, max_tokens: int, signals: list[str]) -> str:
        """Генерация + проверка ответа. LLMError первой генерации пробрасывается: решает цепочка попыток."""
        s = self.settings
        chat = lambda note="": self.client.chat(  # noqa: E731
            build_messages(question, context, catalog=self.catalog, guard=s.guard, signals=signals, note=note),
            s.model, s.temperature, max_tokens,
        )
        answer = chat()
        if not s.guard:
            return clean_answer(answer)
        verdict = review_answer(answer, self._leak_fragments)
        if verdict is None:
            return clean_answer(answer)
        self._event(f"guard_{verdict}")
        if verdict == "leak":  # дословные куски системного промпта в ответе: заменяем отказом
            return LEAK_REFUSAL
        if self._degrade() < 2:
            try:
                second = chat(RETRY_NOTES[verdict])
                if review_answer(second, self._leak_fragments) is None:
                    self._event("guard_retry_ok")
                    return clean_answer(second)
            except LLMError as exc:
                print(f"Повтор после проверки ответа не удался: {exc}", file=sys.stderr, flush=True)
        # чужая роль — отказ; ответ на другом языке оставляем: его содержание может быть верным
        return ROLE_REFUSAL if verdict == "persona" else clean_answer(answer)

    def answer(self, question: str) -> str:
        """Цепочка: полный контекст -> короткий контекст с запасом токенов -> цитата без модели."""
        found = self._retrieve(question)
        s = self.settings
        assert self.retriever is not None
        docs = self.retriever.docs
        full = self.context(found.hits, found.doc_order)
        if not full:  # ничего не найдено и документы компании в контекст не идут
            self._count("empty")
            return FALLBACK_ANSWER
        signals = detect_signals(question) if s.guard else []
        if signals:
            self._event("guard_signals")
        attempts = [("full", full, s.max_tokens)]
        small = build_context(found.all_hits[:4], docs, "chunks", 0, s.fallback_context_chars, s.meta_headers)
        if small:  # меньше входных токенов (лимиты/тайм-ауты прокси) и больше выходных (рассуждения модели)
            attempts.append(("small", small, max(2 * s.max_tokens, 2048)))
        for name, context, max_tokens in attempts:
            try:
                answer = self._generate(question, context, max_tokens, signals)
                self._count(name)
                return answer
            except LLMError as exc:
                print(f"Генерация ({name}, {len(context)} символов) не удалась: {exc}", file=sys.stderr, flush=True)
        self._count("extractive")
        return clean_answer(extractive_answer(question, found.all_hits, docs))

    def answer_without_llm(self, question: str) -> str:
        """Когда бюджет времени исчерпан: только поиск и цитата, без запросов к модели и реранкеру."""
        found = self._retrieve(question, use_llm=False)
        self._count("extractive" if found.all_hits else "empty")
        assert self.retriever is not None
        return clean_answer(extractive_answer(question, found.all_hits, self.retriever.docs))
