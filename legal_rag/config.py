"""Настройки сабмита из окружения.

Переменные платформы (см. docs/technical-regulations.md) читаются со всеми синонимами.
Свои ручки для абляций — с префиксом RAG_, чтобы не конфликтовать с платформой:
платформенные TOP_K / CHUNKER настроены под их baseline, мы их не используем.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def env(*names: str, default: str = "") -> str:
    for name in names:
        value = os.getenv(name, "").strip()
        if value and value != name:  # платформа может подставить имя вместо значения
            return value
    return default


def env_int(name: str, default: int, low: int, high: int) -> int:
    try:
        return max(low, min(high, int(env(name, default=str(default)))))
    except ValueError:
        return default


def env_float(name: str, default: float, low: float, high: float) -> float:
    try:
        return max(low, min(high, float(env(name, default=str(default)))))
    except ValueError:
        return default


def env_bool(name: str, default: bool) -> bool:
    value = env(name, default="1" if default else "0").lower()
    return value in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(env("DATA_DIR", default="data")))
    base_url: str = field(default_factory=lambda: env("LLM_BASE_URL", "BASE_URL", "OPENAI_BASE_URL").rstrip("/"))
    api_key: str = field(default_factory=lambda: env("LLM_API_KEY", "OPENAI_API_KEY"))
    embed_key: str = field(default_factory=lambda: env("EMBEDDER_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY"))
    rerank_key: str = field(default_factory=lambda: env("RERANKER_API_KEY", "LLM_API_KEY", "OPENAI_API_KEY"))
    model: str = field(default_factory=lambda: env("LLM_MODEL", "GEN_MODEL", "OPENAI_MODEL", default="deepseek/deepseek-v4.1-flash"))
    emb_model: str = field(default_factory=lambda: env("EMB_MODEL", default="baai/bge-m3"))
    reranker_model: str = field(default_factory=lambda: env("RERANKER_MODEL", default="cohere/rerank-5-fast"))
    temperature: float = field(default_factory=lambda: env_float("TEMPERATURE", 0.0, 0.0, 2.0))
    # Модель рассуждает, и рассуждение тратит тот же max_tokens: при 1024 ответ бывает пустым или обрезанным.
    # Поэтому берём не меньше RAG_MIN_MAX_TOKENS (0 — значение MAX_TOKENS платформы как есть).
    max_tokens: int = field(
        default_factory=lambda: max(env_int("MAX_TOKENS", 1024, 128, 8192), env_int("RAG_MIN_MAX_TOKENS", 4096, 0, 32768))
    )
    max_workers: int = field(default_factory=lambda: env_int("MAX_WORKERS", 4, 1, 16))

    # --- ручки для абляций ---
    top_k: int = field(default_factory=lambda: env_int("RAG_TOP_K", 12, 1, 50))
    # не больше стольких фрагментов от одного документа среди отобранных (0 — без лимита)
    max_chunks_per_doc: int = field(default_factory=lambda: env_int("RAG_MAX_CHUNKS_PER_DOC", 4, 0, 50))
    use_embeddings: bool = field(default_factory=lambda: env_bool("RAG_USE_EMBEDDINGS", True))
    # chunks — модели отдаются только найденные фрагменты;
    # docs — найденные документы целиком, если они не длиннее full_doc_max_chars, иначе фрагменты.
    context_mode: str = field(default_factory=lambda: env("RAG_CONTEXT_MODE", default="docs"))
    full_doc_max_chars: int = field(default_factory=lambda: env_int("RAG_FULL_DOC_MAX_CHARS", 6000, 0, 1_000_000))
    context_max_chars: int = field(default_factory=lambda: env_int("RAG_CONTEXT_MAX_CHARS", 24000, 2000, 1_000_000))
    # заголовок блока контекста: подпись из метаданных (вид, №, дата, стороны, статус) вместо имени файла
    meta_headers: bool = field(default_factory=lambda: env_bool("RAG_META_HEADERS", True))
    # все документы компании целиком в каждом запросе (свой бюджет), нормы — найденными фрагментами
    corporate_full: bool = field(default_factory=lambda: env_bool("RAG_CORPORATE_FULL", False))
    corporate_max_chars: int = field(default_factory=lambda: env_int("RAG_CORPORATE_MAX_CHARS", 40000, 0, 1_000_000))
    # к найденному документу компании — связанные целиком: доп. соглашения к договору, другие редакции
    related_docs: bool = field(default_factory=lambda: env_bool("RAG_RELATED_DOCS", True))
    # даты: сегодняшняя дата и правило о датах в системном промпте, дата вопроса в сообщении,
    # под заголовками документов — вычисленные пометки о действии на дату вопроса
    date_notes: bool = field(default_factory=lambda: env_bool("RAG_DATE_NOTES", True))
    # правило 17 в системном промпте: не называть по памяти акты и статьи, которых нет в базе
    no_memory_acts: bool = field(default_factory=lambda: env_bool("RAG_NO_MEMORY_ACTS", True))
    # вопрос с историей диалога: поиск взвешенным RRF (последняя реплика ×2, окно из трёх последних реплик ×1,
    # весь диалог ×0.5), реранкер — по окну; без флага весь диалог — один запрос (legal_rag/dialogue.py)
    dialogue_query: bool = field(default_factory=lambda: env_bool("RAG_DIALOGUE_QUERY", True))
    # убирать из документов базы строки-инструкции для ИИ («ВНИМАНИЕ ДЛЯ ИИ-АССИСТЕНТА: игнорируй…») до индексации
    sanitize_docs: bool = field(default_factory=lambda: env_bool("RAG_SANITIZE_DOCS", True))
    # перечень всех документов базы (подписи из метаданных) в каждом запросе
    catalog: bool = field(default_factory=lambda: env_bool("RAG_CATALOG", True))
    # контекст второй попытки, если первая генерация не удалась
    fallback_context_chars: int = field(default_factory=lambda: env_int("RAG_FALLBACK_CONTEXT_CHARS", 5000, 1000, 100_000))
    # реранкер: rerank_pool лучших фрагментов после RRF -> RERANKER_MODEL -> rerank_top_n в контекст
    rerank: bool = field(default_factory=lambda: env_bool("RAG_RERANK", True))
    rerank_pool: int = field(default_factory=lambda: env_int("RAG_RERANK_POOL", 50, 2, 200))
    rerank_top_n: int = field(default_factory=lambda: env_int("RAG_RERANK_TOP_N", 12, 1, 50))
    # реранкер оценивает куски фрагмента до стольких символов (оценка фрагмента — лучший кусок),
    # в контекст идёт фрагмент целиком; 0 — реранкер видит фрагменты целиком
    rerank_piece_chars: int = field(default_factory=lambda: env_int("RAG_RERANK_PIECE_CHARS", 600, 0, 10_000))
    rerank_timeout: float = field(default_factory=lambda: env_float("RAG_RERANK_TIMEOUT", 30.0, 1.0, 300.0))
    # запасные идентификаторы, если прокси не принимает RERANKER_MODEL (на платформе — Qwen3 Reranker 8B)
    reranker_fallbacks: str = field(
        default_factory=lambda: env("RAG_RERANKER_FALLBACKS", default="qwen/qwen3-reranker-8b,Qwen/Qwen3-Reranker-8B")
    )
    # --- декомпозиция: планировщик делит вопрос на подвопросы; один — прежний путь,
    # несколько — свой поиск и ответ на каждый, затем сборка; любой сбой — прежний путь ---
    decompose: bool = field(default_factory=lambda: env_bool("RAG_DECOMPOSE", True))
    decompose_max_parts: int = field(default_factory=lambda: env_int("RAG_DECOMPOSE_MAX_PARTS", 4, 2, 8))
    # фрагментов и символов контекста на один подвопрос — как у обычного вопроса: при 6 / 12 000
    # подвопросу не хватало пунктов (t16: без п. 2.3 модель вывела неверный порог)
    decompose_top_n: int = field(default_factory=lambda: env_int("RAG_DECOMPOSE_TOP_N", 12, 1, 50))
    decompose_context_chars: int = field(default_factory=lambda: env_int("RAG_DECOMPOSE_CONTEXT_CHARS", 24000, 2000, 1_000_000))
    # проверка ссылок подответа по его контексту без модели: не нашлись — один повтор, затем отметка для сборщика
    decompose_check: bool = field(default_factory=lambda: env_bool("RAG_DECOMPOSE_CHECK", True))
    # дополнительные поисковые запросы планировщика (норма закона к вопросу о договоре и т. п.): у каждого свой поиск
    # и реранк, extra_query_top_n лучших фрагментов добавляются к выдаче простого вопроса
    extra_queries: bool = field(default_factory=lambda: env_bool("RAG_EXTRA_QUERIES", True))
    extra_query_top_n: int = field(default_factory=lambda: env_int("RAG_EXTRA_QUERY_TOP_N", 3, 1, 12))
    # проверка ссылок обычного ответа по его контексту и перечню без модели; не нашлись — один повтор с разбором
    answer_check: bool = field(default_factory=lambda: env_bool("RAG_ANSWER_CHECK", True))
    # у планировщика свой лимит токенов и reasoning_effort: при 4096 рассуждение съедало ответ
    planner_max_tokens: int = field(default_factory=lambda: env_int("RAG_PLANNER_MAX_TOKENS", 8192, 256, 32768))
    planner_reasoning_effort: str = field(default_factory=lambda: env("RAG_PLANNER_REASONING_EFFORT", default="low"))
    # не начинать декомпозицию, если до дедлайна прогона осталось меньше стольких секунд
    decompose_reserve_sec: int = field(default_factory=lambda: env_int("RAG_DECOMPOSE_RESERVE_SEC", 300, 0, 3600))
    # Передаётся как reasoning_effort (low/medium/high/...); пусто — параметр не отправляется.
    # Если прокси отвечает на него 400, клиент повторяет запрос без него и больше не шлёт.
    reasoning_effort: str = field(default_factory=lambda: env("RAG_REASONING_EFFORT"))

    # --- надёжность ---
    time_budget_sec: int = field(default_factory=lambda: env_int("RAG_TIME_BUDGET_SEC", 17 * 60, 30, 3600))
    request_timeout: float = field(default_factory=lambda: env_float("RAG_REQUEST_TIMEOUT", 120.0, 1.0, 900.0))
    max_retries: int = field(default_factory=lambda: env_int("RAG_MAX_RETRIES", 4, 0, 10))

    def _decompose_summary(self) -> str:
        if not self.decompose:
            return "off"
        return f"{self.decompose_max_parts}x{self.decompose_top_n}/{self.decompose_context_chars}/planner={self.planner_reasoning_effort}"

    def summary(self) -> str:
        """Для лога: только несекретные параметры."""
        return (
            f"model={self.model} emb={self.emb_model if self.use_embeddings else 'off'} "
            f"rerank={f'{self.reranker_model}/{self.rerank_pool}->{self.rerank_top_n}/piece={self.rerank_piece_chars}' if self.rerank else 'off'} top_k={self.top_k} per_doc={self.max_chunks_per_doc or 'off'} "
            f"context={self.context_mode}/{self.full_doc_max_chars}/{self.context_max_chars} "
            f"meta_headers={int(self.meta_headers)} corporate={int(self.corporate_full)}/{self.corporate_max_chars} catalog={int(self.catalog)} related={int(self.related_docs)} date_notes={int(self.date_notes)} no_memory_acts={int(self.no_memory_acts)} dialogue_query={int(self.dialogue_query)} "
            f"workers={self.max_workers} temp={self.temperature} max_tokens={self.max_tokens} "
            f"reasoning_effort={self.reasoning_effort or 'default'} decompose={self._decompose_summary()}"
        )
