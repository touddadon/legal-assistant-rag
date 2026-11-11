from __future__ import annotations

from contextlib import contextmanager
from typing import Iterator

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import settings
from app.models.entities import Base, Chunk, Document

settings.prepare_dirs()
_engine = create_engine(settings.database_url, connect_args={"check_same_thread": False} if settings.database_url.startswith("sqlite") else {})
SessionLocal = sessionmaker(bind=_engine, expire_on_commit=False)


def init_db() -> None:
    Base.metadata.create_all(_engine)


@contextmanager
def session_scope() -> Iterator[Session]:
    session = SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def get_document(session: Session, document_id: str) -> Document | None:
    return session.get(Document, document_id)


def get_chunks(session: Session, owner: str = "default") -> list[Chunk]:
    return list(session.scalars(select(Chunk).join(Document).where(Document.owner == owner)))


init_db()
