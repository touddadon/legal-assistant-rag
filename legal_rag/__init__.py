"""Ядро RAG для сабмита: без FastAPI и SQLAlchemy.

Модули импортируют друг друга только относительными импортами (`from .x import y`):
`scripts/build_submission.py` превращает пакет в плоские корневые модули для ZIP.
"""
