"""Загрузка базы знаний при старте сервиса (KB_PATH): каталог или ZIP с документами.

Повторный старт ничего не дублирует: документ с тем же содержимым (sha256) уже в базе.
"""

from __future__ import annotations

import logging
from pathlib import Path

from app.rag.service import RAGService
from app.storage.db import session_scope
from legal_rag.kb import _iter_raw, display_name

logger = logging.getLogger(__name__)

SUPPORTED = {".pdf", ".docx", ".txt", ".html", ".htm"}


def preload_knowledge_base(service: RAGService, path: Path) -> int:
    """Загружает документы из path; возвращает число принятых файлов (новых и уже бывших в базе)."""
    if not path.exists():
        logger.warning("KB_PATH=%s не найден — база знаний не загружена", path)
        return 0
    accepted = 0
    with session_scope() as session:
        for name, raw in _iter_raw(path):
            file = Path(name)
            if file.suffix.lower() not in SUPPORTED or file.name.startswith("."):
                continue
            try:
                service.ingest(session, file.name, raw, title=display_name(name))
            except ValueError as exc:
                logger.warning("Пропущен документ %s: %s", name, exc)
                continue
            accepted += 1
    logger.warning("База знаний: %d документов из %s", accepted, path)
    return accepted
