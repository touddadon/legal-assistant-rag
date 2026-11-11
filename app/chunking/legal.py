from __future__ import annotations

import re
from dataclasses import dataclass

from app.ingestion.parsers import ParsedBlock


@dataclass
class LegalChunk:
    ordinal: int
    text: str
    page: int | None = None
    heading: str | None = None
    article: str | None = None
    paragraph: str | None = None
    source_start: int | None = None
    source_end: int | None = None


ARTICLE_RE = re.compile(r"^\s*(?:Статья|Ст\.?)\s*([\d.\-А-Яа-я]+)", re.I | re.M)
PARAGRAPH_RE = re.compile(r"^\s*(?:Пункт|п\.?)[\s№]*([\d.\-]+)", re.I | re.M)


def legal_chunks(blocks: list[ParsedBlock], target_words: int = 750, overlap_words: int = 120) -> list[LegalChunk]:
    result: list[LegalChunk] = []
    ordinal = 0
    # Статья и пункт наследуются следующими блоками: в DOCX каждый абзац — отдельный блок,
    # и без этого номер статьи был только у абзаца с заголовком «Статья N».
    article: str | None = None
    paragraph: str | None = None
    for block in blocks:
        text = re.sub(r"\s+", " ", block.text).strip()
        if not text:
            continue
        article_match = ARTICLE_RE.search(text)
        paragraph_match = PARAGRAPH_RE.search(text)
        if article_match:
            article = article_match.group(1).rstrip(".")
            paragraph = None
        if paragraph_match:
            paragraph = paragraph_match.group(1).rstrip(".")
        words = text.split()
        if len(words) <= target_words:
            result.append(LegalChunk(ordinal, text, block.page, block.heading, article, paragraph, block.source_start, block.source_end))
            ordinal += 1
            continue
        start = 0
        while start < len(words):
            end = min(len(words), start + target_words)
            result.append(LegalChunk(ordinal, " ".join(words[start:end]), block.page, block.heading, article, paragraph))
            ordinal += 1
            if end == len(words):
                break
            start = max(start + 1, end - overlap_words)
    return result
