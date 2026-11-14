"""Пайплайн: база знаний -> индекс -> (поиск, [реранк], контекст, генерация) на каждый вопрос."""

from __future__ import annotations

import re
import sys
import threading
import time
from datetime import date
from collections import Counter
from pathlib import Path

from .chunking import chunk_documents, rerank_pieces
from .config import Settings
from .dialogue import dialogue_query
from .decompose import (
    SubAnswer,
    SubQuestion,
    SUB_ANSWER_INSTRUCTION,
    build_compose_messages,
    build_answer_retry_messages,
    build_planner_messages,
    parse_search,
    build_retry_messages,
    find_unsupported,
    parse_plan,
    parse_sub_answer,
    with_previous,
)
from .dates import document_note, question_period
from .kb import load_documents, strip_ai_instructions
from .llm import LLMClient, LLMError
from .metadata import related_documents
from .prompting import FALLBACK_ANSWER, build_catalog, build_context, build_messages, extractive_answer, system_prompt
from .retrieval import Hit, HybridRetriever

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
        # декомпозиция: single / multi / plan_failed / fallback / no_time; ссылки подответов:
        # cite_ok / cite_fixed / cite_unverified; итог сборщика со ссылкой не из документов: compose_unsupported
        self.decompose_stats: Counter[str] = Counter()
        self.reranker_model = settings.reranker_model
        self.rerank_on = settings.rerank
        self._rerank_failures = 0
        self._lock = threading.Lock()

    def _count(self, outcome: str) -> None:
        with self._lock:
            self.outcomes[outcome] += 1

    def build(self, kb_path: Path) -> None:
        docs = load_documents(kb_path)
        if self.settings.sanitize_docs:
            for doc in docs:
                doc.text, removed = strip_ai_instructions(doc.text)
                for line in removed:
                    print(f"Убрана строка-инструкция для ИИ из «{doc.title}»: {line[:80]}…", file=sys.stderr, flush=True)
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

    def retrieve(self, question: str, keep: int | None = None) -> list[Hit]:
        """keep — сколько фрагментов вернуть (по умолчанию RAG_RERANK_TOP_N или RAG_TOP_K без реранкера)."""
        assert self.retriever is not None, "сначала build()"
        s = self.settings
        cap = s.max_chunks_per_doc
        # диалог: вес последней реплике и окну вокруг неё, вся история — с меньшим весом (RAG_DIALOGUE_QUERY)
        dq = dialogue_query(question) if s.dialogue_query else None
        queries = dq.weighted if dq else [(question, 1.0)]
        if dq:
            self._decompose_stat("dialogue_query")
        if not s.rerank:
            keep = keep or s.top_k
            # с лимитом на документ берём выдачу шире, чтобы было чем заменить отсеянное
            ranked = self.retriever.search_weighted(queries, keep * 4 if cap else keep)
            return select_hits(ranked, keep, cap)
        keep = keep or s.rerank_top_n
        pool = self.retriever.search_weighted(queries, max(s.rerank_pool, keep))
        # у реранкера просим с запасом: часть лучших может отсеять лимит на документ
        ranked = self._rerank(dq.rerank if dq else question, pool, len(pool) if cap else keep)
        return select_hits(ranked, keep, cap)

    def context(self, hits: list[Hit], max_chars: int | None = None, notes: dict[int, str] | None = None) -> str:
        assert self.retriever is not None
        s = self.settings
        return build_context(
            hits,
            self.retriever.docs,
            s.context_mode,
            s.full_doc_max_chars,
            max_chars or s.context_max_chars,
            s.meta_headers,
            corporate_full=s.corporate_full,
            corporate_max_chars=s.corporate_max_chars,
            related=self.related,
            notes=notes,
        )

    def _decompose_stat(self, name: str) -> None:
        with self._lock:
            self.decompose_stats[name] += 1

    def plan(self, question: str) -> tuple[list[SubQuestion] | None, list[str]]:
        """Подвопросы от планировщика (None — сорвался или план негоден) и дополнительные поисковые запросы."""
        s = self.settings
        extra = {"reasoning_effort": s.planner_reasoning_effort} if s.planner_reasoning_effort not in ("", "default") else None
        try:
            raw = self.client.chat(
                build_planner_messages(question, self.catalog, s.decompose_max_parts),
                s.model, s.temperature, s.planner_max_tokens, extra=extra,
            )
        except Exception as exc:  # noqa: BLE001 — сбой планировщика любого рода: отвечаем прежним путём
            print(f"Планировщик не ответил: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            return None, []
        return parse_plan(raw, s.decompose_max_parts), parse_search(raw)

    def _time_left(self, reserve: int) -> bool:
        deadline = getattr(self.client, "deadline", None)
        return deadline is None or time.monotonic() < deadline - reserve

    def date_notes(self, question: str) -> tuple[str, dict[int, str]]:
        """RAG_DATE_NOTES: дата вопроса (строкой) и пометки о действии документов на неё."""
        assert self.retriever is not None
        today = date.today()
        period = question_period(question, today)
        notes = {i: document_note(doc.meta, period, today) for i, doc in self.retriever.docs.items()}
        return (period.label if period else ""), {i: n for i, n in notes.items() if n}

    def answer(self, question: str) -> str:
        """Составной вопрос (RAG_DECOMPOSE) — по частям; простой или при любом сбое — прежним путём."""
        s = self.settings
        search: list[str] = []
        if s.decompose:
            if not self._time_left(s.decompose_reserve_sec):
                self._decompose_stat("no_time")
            else:
                subs, search = self.plan(question)
                if subs is None:
                    self._decompose_stat("plan_failed")
                elif len(subs) == 1:
                    self._decompose_stat("single")
                else:
                    try:
                        answer = self.answer_by_parts(question, subs)
                        self._decompose_stat("multi")
                        self._count("decomposed")
                        return answer
                    except Exception as exc:  # noqa: BLE001 — любой сбой по частям: отвечаем целиком
                        print(f"Ответ по частям не удался ({type(exc).__name__}: {exc}); отвечаю целиком", file=sys.stderr, flush=True)
                        self._decompose_stat("fallback")
        return self.answer_single(question, search if s.extra_queries else [])

    def answer_by_parts(self, question: str, subs: list[SubQuestion]) -> str:
        """Каждый подвопрос: свой поиск (меньше фрагментов), свой ответ в JSON; затем сборка.
        Подвопросы идут по очереди: параллельность к прокси и так занята потоками вопросов.
        Любой сбой — наружу, вызывающий ответит прежним путём."""
        s = self.settings
        assert self.retriever is not None
        # дата и пометки — по исходному вопросу: в подвопросе дата может потеряться
        period_label, notes = self.date_notes(question) if s.date_notes else ("", {})
        parts: list[tuple[str, SubAnswer]] = []
        contexts: list[str] = []
        previous: SubAnswer | None = None
        for sub in subs:
            text = with_previous(sub, previous)
            hits = self.retrieve(text, keep=s.decompose_top_n)
            context = self.context(hits, max_chars=s.decompose_context_chars, notes=notes) if hits else ""
            contexts.append(context)
            messages = build_messages(
                text, context, catalog=self.catalog, date_rule=s.date_notes, period_label=period_label,
                no_memory_acts=s.no_memory_acts,
            )
            messages[-1]["content"] += SUB_ANSWER_INSTRUCTION
            previous = parse_sub_answer(self.client.chat(messages, s.model, s.temperature, s.max_tokens))
            if s.decompose_check and context:
                previous = self._checked(previous, messages, context)
            parts.append((sub.text, previous))
        system = system_prompt(s.no_memory_acts, s.date_notes)
        composed = self.client.chat(
            build_compose_messages(system, question, parts, catalog=self.catalog), s.model, s.temperature, s.max_tokens
        )
        if s.decompose_check:
            # сборщик мог добавить или исказить ссылку: проверяем по контекстам всех частей
            missing = find_unsupported(SubAnswer(composed), "\n\n".join(contexts), self.catalog)
            if missing:
                self._decompose_stat("compose_unsupported")
                raise ValueError(f"в ответе сборщика ссылки не из документов: {', '.join(missing)}")
        return clean_answer(composed)

    def _checked(self, sub: SubAnswer, messages: list[dict], context: str) -> SubAnswer:
        """Ссылки подответа есть в его контексте? Нет — один повтор с замечанием; снова нет — отметка
        unverified для сборщика."""
        s = self.settings
        missing = find_unsupported(sub, context, self.catalog)
        if not missing:
            self._decompose_stat("cite_ok")
            return sub
        retry = build_retry_messages(messages, sub, missing)
        again = parse_sub_answer(self.client.chat(retry, s.model, s.temperature, s.max_tokens))
        if not find_unsupported(again, context, self.catalog):
            self._decompose_stat("cite_fixed")
            return again
        self._decompose_stat("cite_unverified")
        again.status = "unverified"
        return again

    def answer_single(self, question: str, search: list[str] | tuple[str, ...] = ()) -> str:
        """Цепочка: полный контекст -> короткий контекст с запасом токенов -> цитата без модели.
        search — дополнительные запросы планировщика: каждый даёт RAG_EXTRA_QUERY_TOP_N своих лучших фрагментов
        (свой поиск и реранк) в конец выдачи — например, норму закона к вопросу о договоре."""
        hits = self.retrieve(question)
        seen = {h.chunk.chunk_id for h in hits}
        for query in search:
            for hit in self.retrieve(query, keep=self.settings.extra_query_top_n):
                if hit.chunk.chunk_id not in seen:
                    seen.add(hit.chunk.chunk_id)
                    hits.append(hit)
                    self._decompose_stat("search_added")
        if not hits:
            self._count("empty")
            return FALLBACK_ANSWER
        s = self.settings
        assert self.retriever is not None
        period_label, notes = self.date_notes(question) if s.date_notes else ("", {})
        attempts = [
            ("full", self.context(hits, notes=notes), s.max_tokens),
            # меньше входных токенов (лимиты/тайм-ауты прокси) и больше выходных (рассуждения модели)
            (
                "small",
                build_context(hits[:4], self.retriever.docs, "chunks", 0, s.fallback_context_chars, s.meta_headers, notes=notes),
                max(2 * s.max_tokens, 2048),
            ),
        ]
        for name, context, max_tokens in attempts:
            messages = build_messages(
                question, context, catalog=self.catalog, date_rule=s.date_notes, period_label=period_label,
                no_memory_acts=s.no_memory_acts,
            )
            try:
                answer = self.client.chat(messages, s.model, s.temperature, max_tokens)
                self._count(name)
                if s.answer_check:
                    answer = self._checked_answer(answer, messages, context, max_tokens)
                return clean_answer(answer)
            except LLMError as exc:
                print(f"Генерация ({name}, {len(context)} символов) не удалась: {exc}", file=sys.stderr, flush=True)
        self._count("extractive")
        return clean_answer(extractive_answer(question, hits, self.retriever.docs))

    def _checked_answer(self, answer: str, messages: list[dict], context: str, max_tokens: int) -> str:
        """RAG_ANSWER_CHECK: ссылки ответа (№, статьи, пункты, NNN-ФЗ, кодексы) есть в контексте или перечне?
        Нет — один повтор с черновиком и разбором; берём повтор, только если проблемных ссылок в нём меньше."""
        s = self.settings
        missing = find_unsupported(SubAnswer(answer), context, self.catalog)
        if not missing:
            self._decompose_stat("answer_cite_ok")
            return answer
        if not self._time_left(s.decompose_reserve_sec):
            self._decompose_stat("answer_cite_no_time")
            return answer
        try:
            again = self.client.chat(
                build_answer_retry_messages(messages, answer, missing), s.model, s.temperature, max_tokens
            )
        except LLMError as exc:
            print(f"Повтор ответа после проверки ссылок не удался: {exc}", file=sys.stderr, flush=True)
            self._decompose_stat("answer_cite_error")
            return answer
        left = find_unsupported(SubAnswer(again), context, self.catalog)
        if len(left) < len(missing):
            self._decompose_stat("answer_cite_fixed" if not left else "answer_cite_partly")
            return again
        self._decompose_stat("answer_cite_unfixed")
        return answer

    def answer_without_llm(self, question: str) -> str:
        """Когда бюджет времени исчерпан: только поиск и цитата, без запросов к модели и реранкеру."""
        assert self.retriever is not None, "сначала build()"
        hits = self.retriever.search(question, self.settings.top_k)
        self._count("extractive" if hits else "empty")
        assert self.retriever is not None
        return clean_answer(extractive_answer(question, hits, self.retriever.docs))
