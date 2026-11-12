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
    max_tokens: int = field(default_factory=lambda: env_int("MAX_TOKENS", 1024, 128, 8192))
    max_workers: int = field(default_factory=lambda: env_int("MAX_WORKERS", 4, 1, 16))

    # --- ручки для абляций ---
    top_k: int = field(default_factory=lambda: env_int("RAG_TOP_K", 8, 1, 50))
    use_embeddings: bool = field(default_factory=lambda: env_bool("RAG_USE_EMBEDDINGS", True))
    # chunks — модели отдаются только найденные фрагменты;
    # docs — найденные документы целиком, если они не длиннее full_doc_max_chars, иначе фрагменты.
    context_mode: str = field(default_factory=lambda: env("RAG_CONTEXT_MODE", default="docs"))
    full_doc_max_chars: int = field(default_factory=lambda: env_int("RAG_FULL_DOC_MAX_CHARS", 6000, 0, 1_000_000))
    context_max_chars: int = field(default_factory=lambda: env_int("RAG_CONTEXT_MAX_CHARS", 12000, 2000, 1_000_000))
    # заголовок блока контекста: подпись из метаданных (вид, №, дата, стороны, статус) вместо имени файла
    meta_headers: bool = field(default_factory=lambda: env_bool("RAG_META_HEADERS", True))
    # все документы компании целиком в каждом запросе (свой бюджет), нормы — найденными фрагментами
    corporate_full: bool = field(default_factory=lambda: env_bool("RAG_CORPORATE_FULL", True))
    corporate_max_chars: int = field(default_factory=lambda: env_int("RAG_CORPORATE_MAX_CHARS", 40000, 0, 1_000_000))
    # перечень всех документов базы (подписи из метаданных) в каждом запросе
    catalog: bool = field(default_factory=lambda: env_bool("RAG_CATALOG", True))
    # контекст второй попытки, если первая генерация не удалась
    fallback_context_chars: int = field(default_factory=lambda: env_int("RAG_FALLBACK_CONTEXT_CHARS", 5000, 1000, 100_000))
    # --- реранкер: широкий пул после RRF -> RERANKER_MODEL -> rerank_top_n лучших ---
    rerank: bool = field(default_factory=lambda: env_bool("RAG_RERANK", True))
    rerank_pool: int = field(default_factory=lambda: env_int("RAG_RERANK_POOL", 40, 2, 200))
    rerank_top_n: int = field(default_factory=lambda: env_int("RAG_RERANK_TOP_N", 8, 1, 50))
    rerank_timeout: float = field(default_factory=lambda: env_float("RAG_RERANK_TIMEOUT", 30.0, 1.0, 300.0))
    # запасные идентификаторы, если прокси отвергает RERANKER_MODEL (на платформе — Qwen3 Reranker 8B)
    reranker_fallbacks: str = field(
        default_factory=lambda: env("RAG_RERANKER_FALLBACKS", default="qwen/qwen3-reranker-8b,Qwen/Qwen3-Reranker-8B")
    )
    # --- multi-query: планировщик (один короткий вызов модели) даёт самостоятельный вопрос и запросы ---
    multiquery: bool = field(default_factory=lambda: env_bool("RAG_MULTIQUERY", True))
    planner_max_tokens: int = field(default_factory=lambda: env_int("RAG_PLANNER_MAX_TOKENS", 1024, 64, 8192))
    planner_timeout: float = field(default_factory=lambda: env_float("RAG_PLANNER_TIMEOUT", 45.0, 1.0, 300.0))
    planner_reasoning_effort: str = field(default_factory=lambda: env("RAG_PLANNER_REASONING_EFFORT", default="low"))
    # если все документы компании и так целиком в контексте, слоты поиска отдаются только нормам
    law_only_search: bool = field(default_factory=lambda: env_bool("RAG_LAW_ONLY_SEARCH", True))
    # вся база знаний целиком в каждом запросе (окно модели — 1 млн токенов); поиск только подсказывает, где смотреть
    full_kb: bool = field(default_factory=lambda: env_bool("RAG_FULL_KB", False))
    full_kb_max_chars: int = field(default_factory=lambda: env_int("RAG_FULL_KB_MAX_CHARS", 400_000, 1000, 5_000_000))
    # --- защита от джейлбрейков ---
    # строки-инструкции для ИИ вырезаются из документов базы до индексации
    sanitize_docs: bool = field(default_factory=lambda: env_bool("RAG_SANITIZE_DOCS", True))
    # маркеры вокруг вопроса, напоминание и разбор приёмов после него, проверка ответа (утечка промпта, язык, роль)
    guard: bool = field(default_factory=lambda: env_bool("RAG_GUARD", True))
    # при нехватке времени отключать необязательные шаги (планировщик, затем реранкер и повтор после проверки ответа)
    adaptive: bool = field(default_factory=lambda: env_bool("RAG_ADAPTIVE", True))
    # Передаётся как reasoning_effort (low/medium/high/...); пусто — параметр не отправляется.
    # Если прокси отвечает на него 400, клиент повторяет запрос без него и больше не шлёт.
    reasoning_effort: str = field(default_factory=lambda: env("RAG_REASONING_EFFORT"))

    # --- надёжность ---
    time_budget_sec: int = field(default_factory=lambda: env_int("RAG_TIME_BUDGET_SEC", 17 * 60, 30, 3600))
    request_timeout: float = field(default_factory=lambda: env_float("RAG_REQUEST_TIMEOUT", 120.0, 1.0, 900.0))
    max_retries: int = field(default_factory=lambda: env_int("RAG_MAX_RETRIES", 4, 0, 10))

    def summary(self) -> str:
        """Для лога: только несекретные параметры."""
        return (
            f"model={self.model} emb={self.emb_model if self.use_embeddings else 'off'} "
            f"rerank={f'{self.reranker_model}/{self.rerank_pool}->{self.rerank_top_n}' if self.rerank else 'off'} top_k={self.top_k} "
            f"multiquery={int(self.multiquery)} law_only_search={int(self.law_only_search)} "
            f"context={self.context_mode}/{self.full_doc_max_chars}/{self.context_max_chars} full_kb={int(self.full_kb)} "
            f"meta_headers={int(self.meta_headers)} corporate={int(self.corporate_full)}/{self.corporate_max_chars} catalog={int(self.catalog)} "
            f"sanitize_docs={int(self.sanitize_docs)} guard={int(self.guard)} adaptive={int(self.adaptive)} "
            f"workers={self.max_workers} temp={self.temperature} max_tokens={self.max_tokens} "
            f"reasoning_effort={self.reasoning_effort or 'default'}"
        )
