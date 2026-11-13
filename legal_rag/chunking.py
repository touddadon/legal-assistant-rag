"""Структурное разбиение юридических документов на фрагменты.

Документ режется по абзацам (строкам). Фрагмент начинается на структурной границе:
заголовок раздела («3. Арендная плата»), статья («Статья 70.»), пункт («3.1.», «1.»).
Мелкие соседние пункты склеиваются до `target_chars`, абзац длиннее `max_chars`
режется по предложениям. Каждый фрагмент знает свой документ, раздел и номера пунктов.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .kb import KBDocument

ARTICLE_RE = re.compile(r"^\s*Статья\s+(\d+(?:\.\d+)*)\.(?:\s|$)", re.I)
# Редакционные пометки («Пункт 1.7 изменен с ...») относятся к следующему за ними пункту.
NOTE_RE = re.compile(r"^\s*(?:Статья|Часть|Пункт|Подпункт|Абзац)\s+[\w.]+\s.*\b(?:изменен|дополнен|утратил|введен|признан)", re.I)
CLAUSE_RE = re.compile(r"^\s*(\d+(?:\.\d+)*)\.\s+\S")
SUBITEM_RE = re.compile(r"^\s*(\d+|[а-яa-z])\)\s")
SENTENCE_RE = re.compile(r"(?<=[.;:!?])\s+(?=[А-ЯA-Z0-9«\"(])")


@dataclass
class Chunk:
    chunk_id: int
    doc_id: int
    ordinal: int  # порядковый номер внутри документа
    text: str
    section: str | None = None
    clauses: list[str] = field(default_factory=list)


def is_heading(line: str) -> bool:
    """Короткая строка без завершающей пунктуации: «3. Арендная плата», «Статья 70. ...»."""
    stripped = line.strip()
    if ARTICLE_RE.match(stripped):
        return True
    if len(stripped) > 90 or stripped.endswith((".", ":", ";", ",")):
        return False
    match = CLAUSE_RE.match(stripped)
    return bool(match) and "." not in match.group(1)


def is_boundary(line: str) -> bool:
    return is_heading(line) or bool(CLAUSE_RE.match(line)) or bool(NOTE_RE.match(line))


def split_long(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]
    parts: list[str] = []
    current = ""
    for sentence in SENTENCE_RE.split(text):
        while len(sentence) > max_chars:  # предложение-монстр режем по длине
            if current:
                parts.append(current)
                current = ""
            parts.append(sentence[:max_chars])
            sentence = sentence[max_chars:]
        if current and len(current) + 1 + len(sentence) > max_chars:
            parts.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}".strip()
    if current:
        parts.append(current)
    return parts


def chunk_document(doc: KBDocument, start_id: int = 0, target_chars: int = 1200, max_chars: int = 2400) -> list[Chunk]:
    lines = [line.strip() for line in doc.text.split("\n") if line.strip()]
    chunks: list[Chunk] = []
    buffer: list[str] = []
    section: str | None = None
    buffer_section: str | None = None

    def flush() -> None:
        nonlocal buffer
        if not buffer:
            return
        text = "\n".join(buffer)
        for piece in split_long(text, max_chars):
            clauses = []
            for line in piece.split("\n"):
                article = ARTICLE_RE.match(line)
                clause = CLAUSE_RE.match(line)
                if article:
                    clauses.append(f"ст. {article.group(1)}")
                elif clause and not is_heading(line):
                    clauses.append(clause.group(1))
            chunks.append(Chunk(start_id + len(chunks), doc.doc_id, len(chunks), piece, buffer_section, clauses))
        buffer = []

    for line in lines:
        size = sum(len(x) + 1 for x in buffer)
        if is_heading(line):
            flush()
            section = line
            buffer_section = section
            buffer.append(line)
            continue
        if buffer and size + len(line) > target_chars and (is_boundary(line) or size + len(line) > max_chars):
            flush()
            buffer_section = section
        if not buffer:
            buffer_section = section
        buffer.append(line)
    flush()
    return chunks


def chunk_documents(docs: list[KBDocument], target_chars: int = 1200, max_chars: int = 2400) -> list[Chunk]:
    result: list[Chunk] = []
    for doc in docs:
        result.extend(chunk_document(doc, len(result), target_chars, max_chars))
    return result


def chunk_search_text(chunk: Chunk, doc: KBDocument) -> str:
    """Текст для индексации: имя документа и раздел помогают и BM25, и эмбеддингам."""
    header = doc.title if not chunk.section or chunk.text.startswith(chunk.section) else f"{doc.title} — {chunk.section}"
    return f"{header}\n{chunk.text}"


def rerank_pieces(chunk: Chunk, doc: KBDocument, piece_chars: int) -> list[str]:
    """Тексты для реранкера: фрагмент, порезанный по предложениям на куски до piece_chars,
    каждый с той же шапкой (документ и раздел), что и в chunk_search_text. 0 — фрагмент целиком."""
    full = chunk_search_text(chunk, doc)
    if not piece_chars or len(chunk.text) <= piece_chars * 3 // 2:
        return [full]
    header = full[: len(full) - len(chunk.text)]
    return [header + piece for piece in split_long(chunk.text, piece_chars)]
