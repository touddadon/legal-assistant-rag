from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path

from bs4 import BeautifulSoup
from docx import Document as DocxDocument
from pypdf import PdfReader


@dataclass
class ParsedBlock:
    text: str
    page: int | None = None
    heading: str | None = None
    source_start: int | None = None
    source_end: int | None = None


@dataclass
class ParsedDocument:
    blocks: list[ParsedBlock]
    scanned: bool = False


def parse_document(filename: str, content: bytes) -> ParsedDocument:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(content))
        blocks = []
        for page_no, page in enumerate(reader.pages, 1):
            text = (page.extract_text() or "").strip()
            if text:
                blocks.append(ParsedBlock(text=text, page=page_no))
        return ParsedDocument(blocks, scanned=not blocks and len(reader.pages) > 0)
    if suffix == ".docx":
        doc = DocxDocument(io.BytesIO(content))
        blocks = [ParsedBlock(p.text.strip(), heading=p.style.name if p.style else None) for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            rows = [" | ".join(cell.text.strip() for cell in row.cells) for row in table.rows]
            if rows:
                blocks.append(ParsedBlock("\n".join(rows), heading="TABLE"))
        return ParsedDocument(blocks)
    if suffix in {".html", ".htm"}:
        soup = BeautifulSoup(content, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        blocks = []
        for node in soup.find_all(["h1", "h2", "h3", "p", "li", "table"]):
            text = " ".join(node.get_text(" ", strip=True).split())
            if text:
                blocks.append(ParsedBlock(text, heading=node.name))
        return ParsedDocument(blocks)
    if suffix == ".txt":
        text = content.decode("utf-8-sig", errors="replace")
        return ParsedDocument([ParsedBlock(text=text)] if text.strip() else [])
    raise ValueError("Поддерживаются только PDF, DOCX, TXT и HTML")
