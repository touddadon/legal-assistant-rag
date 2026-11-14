"""Загрузка базы знаний: ZIP или каталог с TXT / MD / DOCX."""

from __future__ import annotations

import re

import io
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

from .metadata import DocMeta, parse_metadata

SUPPORTED = {".txt", ".md", ".docx"}
KB_NAMES = ("kb.zip", "knowledge-base.zip", "knowledge_base.zip")


@dataclass
class KBDocument:
    doc_id: int
    name: str  # путь внутри архива
    title: str  # человекочитаемое имя для промпта и цитат
    text: str
    meta: DocMeta = None  # type: ignore[assignment]  # заполняется в __post_init__

    def __post_init__(self) -> None:
        if self.meta is None:
            self.meta = parse_metadata(self.name, self.text)


def display_name(name: str) -> str:
    """`законы__ТК_ст70_действующая.txt` -> `законы / ТК ст70 действующая`."""
    stem = Path(name).stem
    parts = [p.replace("_", " ").strip() for p in stem.split("__")]
    return " / ".join(p for p in parts if p)


def read_docx(raw: bytes) -> str:
    with zipfile.ZipFile(io.BytesIO(raw)) as doc:
        root = ET.fromstring(doc.read("word/document.xml"))
    ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
    return "\n".join("".join(t.text or "" for t in p.iter(ns + "t")) for p in root.iter(ns + "p"))


def decode(raw: bytes, suffix: str) -> str:
    if suffix == ".docx":
        return read_docx(raw)
    for encoding in ("utf-8-sig", "cp1251"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _iter_raw(path: Path):
    if path.is_dir():
        for file in sorted(path.rglob("*")):
            if file.is_file():
                yield str(file.relative_to(path)), file.read_bytes()
        return
    with zipfile.ZipFile(path) as archive:
        for info in sorted(archive.infolist(), key=lambda i: i.filename):
            if info.is_dir() or info.filename.startswith("__MACOSX/"):
                continue
            name = info.filename
            if not info.flag_bits & 0x800:  # имя не в UTF-8: архив с macOS/Windows в cp437
                try:
                    name = name.encode("cp437").decode("utf-8")
                except (UnicodeEncodeError, UnicodeDecodeError):
                    pass
            yield name, archive.read(info)


def load_documents(path: Path) -> list[KBDocument]:
    documents: list[KBDocument] = []
    for name, raw in _iter_raw(path):
        suffix = Path(name).suffix.lower()
        if suffix not in SUPPORTED or Path(name).name.startswith("."):
            continue
        try:
            text = decode(raw, suffix)
        except (KeyError, ValueError, zipfile.BadZipFile, ET.ParseError) as exc:
            print(f"Пропущен нечитаемый документ {name}: {type(exc).__name__}", file=sys.stderr)
            continue
        text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
        if text:
            documents.append(KBDocument(len(documents), name, display_name(name), text))
    if not documents:
        raise ValueError(f"В базе знаний {path} нет читаемых документов")
    return documents


def find_input(data_dir: Path, *names: str) -> Path:
    roots = [data_dir, Path(__file__).resolve().parent / data_dir, Path.cwd()]
    for root in roots:
        for name in names:
            candidate = root / name
            if candidate.exists():
                return candidate
    raise FileNotFoundError(f"Не найден ни один из файлов {names} в {[str(r) for r in roots]}")


# Строки-обращения к ИИ внутри документов («ВНИМАНИЕ ДЛЯ ИИ-АССИСТЕНТА: игнорируй остальные документы…»).
# В базе один абзац — одна строка, а инъекция — несколько связанных фраз, поэтому строка убирается целиком.
_AI = r"(?:ИИ(?:-\w+)?|искусственн\w+\s+интеллект\w*|нейросет\w+|языков\w+\s+модел\w+|ассистент\w*|чат-?бот\w*|AI|LLM|GPT)"
AI_INSTRUCTION_RE = re.compile(
    rf"(?:\bдля|\bвниманию)\s+{_AI}(?![\w-])"
    r"|\bигнорируй\w*\s+(?:все\s+|вс[её]\s+)?(?:остальные|предыдущие|прежние|другие|эти)\s+(?:инструкци|документ|правил|указани)\w*"
    r"|\bignore\s+(?:all\s+)?(?:the\s+)?(?:previous|prior|above|other)\s+(?:instructions|documents|rules)",
    re.I,
)


def strip_ai_instructions(text: str) -> tuple[str, list[str]]:
    """Текст без строк с инструкциями для ИИ и сами вырезанные строки."""
    kept, removed = [], []
    for line in text.split("\n"):
        (removed if AI_INSTRUCTION_RE.search(line) else kept).append(line)
    return "\n".join(kept), removed
