"""Метаданные документа базы знаний: категория, вид, номер, дата, стороны, статус редакции.

Всё извлекается детерминированно из имени файла и первых строк текста, без LLM.
Если поле не распознано, оно остаётся пустым — подпись документа просто короче.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

CORPORATE = "corporate"
LAW = "law"

MONTHS = {
    "января": 1, "февраля": 2, "марта": 3, "апреля": 4, "мая": 5, "июня": 6,
    "июля": 7, "августа": 8, "сентября": 9, "октября": 10, "ноября": 11, "декабря": 12,
}
DATE_RE = re.compile(r"(\d{1,2})\.(\d{1,2})\.(\d{4})|(\d{1,2})\s+(" + "|".join(MONTHS) + r")\s+(\d{4})", re.I)
NUMBER_RE = re.compile(r"№\s*([\w./-]+)")
HEADING_RE = re.compile(
    r"^\s*(ДОГОВОР|ДОПОЛНИТЕЛЬНОЕ СОГЛАШЕНИЕ|СОГЛАШЕНИЕ|РЕГЛАМЕНТ|ПОЛОЖЕНИЕ|ПОЛИТИКА|ИНСТРУКЦИЯ|ПРИКАЗ|"
    r"РАСПОРЯЖЕНИЕ|СЛУЖЕБНАЯ ЗАПИСКА|ПИСЬМО|ПРОТОКОЛ|АКТ|ДОВЕРЕННОСТЬ|СПЕЦИФИКАЦИЯ|ПРИЛОЖЕНИЕ)\b"
)
PARTY_RE = re.compile(r"\b(?:ООО|АО|ПАО|ЗАО|ИП)\s+«[^»]+»")
PARENT_RE = re.compile(r"^\s*к\s+(.+?)\s*№\s*([\w./-]+)", re.I)
LOST_RE = re.compile(r"^\s*(?:РЕДАКЦИЯ\s+)?УТРАТИЛ[АИ]?\s+СИЛУ(?:\s+с\s+(\S+))?", re.I)
IN_FORCE_RE = re.compile(r"\bДействует\s+с\s+(\d{1,2}\.\d{1,2}\.\d{4})", re.I)
EDITION_RE = re.compile(r"\bРедакция\s+от\s+(\d{1,2}\.\d{1,2}\.\d{4})", re.I)
LAW_CODES = {"НК": "НК РФ", "ТК": "ТК РФ", "ГК": "ГК РФ", "КоАП": "КоАП РФ", "УК": "УК РФ", "АПК": "АПК РФ", "ГПК": "ГПК РФ"}
LAW_CODE_RE = re.compile(r"\b(" + "|".join(LAW_CODES) + r")\s+РФ\b")
FZ_RE = re.compile(r"\bN\s*(\d+-ФЗ)\b")
ARTICLE_RE = re.compile(r"Статья\s+(\d+(?:\.\d+)*)\.\s*(.*)")
EXPORT_RE = re.compile(r"^\s*Дата выгрузки:\s*(\d{1,2}\.\d{1,2}\.\d{4})", re.M)
DATE_TEXT = r"(\d{1,2}\.\d{1,2}\.\d{4}|\d{1,2}\s+(?:" + "|".join(MONTHS) + r")\s+\d{4})"
# «Статья 59 изменена с 1 марта 2027 г.», «Пункт 3 изменен с …», «изменения, вступающие в силу с 1 января 2007 г.»
CHANGE_RE = re.compile(r"(?:изменен\w*|дополнен\w*|введен\w*|вступающ\w*\s+в\s+силу|вступает\s+в\s+силу)\s+с\s+" + DATE_TEXT, re.I)
# изменение статьи целиком: «Статья 59 изменена с 1 марта 2027 г.» (а не отдельного пункта)
ARTICLE_CHANGE_RE = re.compile(r"^\s*Статья\s+[\d.]+\s+(?:изменен\w*|дополнен\w*)\s+с\s+" + DATE_TEXT, re.I | re.M)
VALID_TO_RE = re.compile(r"действует\s+до\s+" + DATE_TEXT, re.I)
AUTO_RENEW_RE = re.compile(r"автоматически\s+продлева", re.I)
ABBREV_RE = re.compile(r"(«[^»]*»|\b(?:ООО|АО|ПАО|ЗАО|ИП|РФ)\b)")


@dataclass
class DocMeta:
    category: str  # CORPORATE | LAW
    group: str = ""  # папка или префикс имени файла: «документы компании», «законы»
    kind: str = ""  # «Договор поставки», «Регламент согласования договоров ООО «МЕРИДИАН»», «Статья закона»
    number: str = ""
    date: str = ""  # дд.мм.гггг — дата документа или редакции
    parties: list[str] = field(default_factory=list)
    parent: str = ""  # «договору поставки № П-17/2024» для доп. соглашений и приложений
    author: str = ""  # подразделение-отправитель письма или записки: «Служба комплаенс»
    subject: str = ""  # тема письма или записки: «О санкционной проверке иностранных контрагентов»
    status: str = ""  # «действует с 01.03.2025», «УТРАТИЛ СИЛУ с 01.03.2025», «действующая редакция»
    lost_force: bool = False
    law_code: str = ""  # «НК РФ», «152-ФЗ»
    article: str = ""
    article_title: str = ""
    as_of: str = ""  # дата выгрузки нормы
    # --- даты действия (дд.мм.гггг; пусто — неизвестно) ---
    valid_from: str = ""  # с какой даты действует документ или редакция
    valid_to: str = ""  # до какой даты (утратил силу с / действует до)
    auto_renew: bool = False  # договор продлевается автоматически
    changes: list[str] = field(default_factory=list)  # нормы: даты изменений статьи и её пунктов, по возрастанию
    article_changes: list[str] = field(default_factory=list)  # нормы: даты изменений статьи целиком

    @property
    def label(self) -> str:
        """Однострочная подпись для заголовка блока контекста и каталога."""
        if self.category == LAW and self.article:
            head = f"{self.law_code}, ст. {self.article}".lstrip(", ")
            if self.article_title:
                head += f" «{self.article_title}»"
            parts = [head]
            if self.status:
                parts.append(self.status + (f" (по состоянию на {self.as_of})" if self.as_of else ""))
            return "; ".join(parts)
        head = self.kind or "Документ"
        if self.number:
            head += f" № {self.number}"
        if self.date:
            head += f" от {self.date}"
        if self.author:
            head += f" ({self.author})"
        if self.subject:
            head += f" «{self.subject}»"
        parts = [head]
        if self.parent:
            parts.append(f"к {self.parent}")
        if self.parties:
            parts.append("стороны: " + ", ".join(self.parties))
        if self.status:
            parts.append(self.status)
        return "; ".join(parts)


def normalize_date(text: str) -> str:
    match = DATE_RE.search(text)
    if not match:
        return ""
    if match.group(1):
        day, month, year = int(match.group(1)), int(match.group(2)), match.group(3)
    else:
        day, month, year = int(match.group(4)), MONTHS[match.group(5).lower()], match.group(6)
    return f"{day:02d}.{month:02d}.{year}"


def sentence_case(text: str) -> str:
    """«РЕГЛАМЕНТ СОГЛАСОВАНИЯ ДОГОВОРОВ ООО «МЕРИДИАН»» -> «Регламент согласования договоров ООО «МЕРИДИАН»»."""
    pieces = ABBREV_RE.split(text)
    out = [p if ABBREV_RE.fullmatch(p) else p.lower() for p in pieces]
    result = "".join(out).strip()
    return result[:1].upper() + result[1:]


def split_name(name: str) -> tuple[str, str]:
    """`законы__НК_ст164_действующая.txt` -> («законы», «НК ст164 действующая»)."""
    path = Path(name)
    stem = path.stem
    if "__" in stem:
        group, rest = stem.split("__", 1)
    else:
        group, rest = (path.parent.name if path.parent.name not in {"", "."} else ""), stem
    return group.replace("_", " ").strip(), rest.replace("__", " ").replace("_", " ").strip()


def is_law(group: str, text: str) -> bool:
    head = text[:600]
    if re.search(r"закон|кодекс|норматив", group, re.I):
        return True
    if re.match(r"\s*Источник:", head) or "garant.ru" in head or "consultant.ru" in head:
        return True
    return bool(re.match(r"\s*Статья\s+\d", head))


def parse_law(meta: DocMeta, rest: str, text: str) -> None:
    head = text.split("\n", 1)[0]
    code = LAW_CODE_RE.search(head)
    fz = FZ_RE.search(head)
    meta.law_code = LAW_CODES[code.group(1)] if code else (fz.group(1) if fz else "")
    if not meta.law_code:  # имя файла: «152ФЗ ст9 действующая», «НК ст164 действующая»
        name_code = re.match(r"(\d+)\s*ФЗ|(" + "|".join(LAW_CODES) + r")\b", rest)
        if name_code:
            meta.law_code = f"{name_code.group(1)}-ФЗ" if name_code.group(1) else LAW_CODES[name_code.group(2)]
    article = ARTICLE_RE.search(head)
    if article:
        meta.article = article.group(1)
        title = re.sub(r"^(?:" + "|".join(LAW_CODES) + r")\s+РФ\s+", "", article.group(2))
        quoted = re.search(r"[\"«]([^\"»]+)[\"»]", title)
        if title.startswith("Федеральный закон") and quoted:
            title = quoted.group(1)
        else:
            title = title.split(". ", 1)[0].rstrip(".")
        meta.article_title = title[:120]
    else:
        name_article = re.search(r"ст\.?\s*(\d+(?:\.\d+)*)", rest)
        meta.article = name_article.group(1) if name_article else ""
    meta.kind = "Статья закона"
    export = EXPORT_RE.search(text[:1000])
    meta.as_of = export.group(1) if export else ""
    lowered = rest.lower()
    if "утратил" in lowered:
        meta.status, meta.lost_force = "УТРАТИЛА СИЛУ", True
    elif "действующ" in lowered:
        meta.status = "действующая редакция"


def parse_corporate(meta: DocMeta, rest: str, text: str) -> None:
    lines = [line.strip() for line in text.split("\n")[:8] if line.strip()]
    heading_idx = next((i for i, line in enumerate(lines) if HEADING_RE.match(line)), None)
    if heading_idx is not None:
        heading = lines[heading_idx]
        number = NUMBER_RE.search(heading)
        meta.number = number.group(1).rstrip(".") if number else ""
        kind = NUMBER_RE.split(heading, 1)[0] if number else heading
        meta.kind = sentence_case(re.split(r"\s+от\s+\d", kind, maxsplit=1)[0].strip(" ,"))
        meta.date = normalize_date(heading[number.end():]) if number else ""
    outgoing = next((line for line in lines if re.match(r"Исх\.\s*№", line)), "")
    if outgoing:
        meta.kind = meta.kind or "Письмо"
        meta.number = meta.number or NUMBER_RE.search(outgoing).group(1)
        meta.date = meta.date or normalize_date(outgoing)
    anchor = heading_idx if heading_idx is not None else (lines.index(outgoing) if outgoing else None)
    if anchor is not None:
        # «ООО «МЕРИДИАН» / Служба комплаенс / Исх. № ...»: строка между организацией и шапкой — отправитель
        before = [line for line in lines[:anchor] if not PARTY_RE.fullmatch(line.upper()) and len(line) <= 60]
        meta.author = before[-1] if before and not LOST_RE.match(before[-1]) else ""
        # тема письма или записки — первая строка «О ...» / «Об ...» в пределах трёх строк после шапки
        for line in lines[anchor + 1 : anchor + 4]:
            if re.match(r"^Об?\s+\w", line) and len(line) <= 150:
                meta.subject = line.rstrip(".")
                break
    if not meta.kind:
        meta.kind = re.sub(r"\s+(?:ред|редакция)\b.*$", "", rest).strip() or "Документ"
    for line in lines:
        parent = PARENT_RE.match(line)
        if parent and not meta.parent:
            meta.parent = f"{parent.group(1)} № {parent.group(2)}"
    if not meta.date:
        for pattern in (r"—\s*(.+)$", r"Редакция\s+от\s+(.+)$"):
            for line in lines:
                if PARENT_RE.match(line):
                    continue
                found = re.search(pattern, line)
                if found and normalize_date(found.group(1)):
                    meta.date = normalize_date(found.group(1))
                    break
            if meta.date:
                break
    edition = next((EDITION_RE.search(line) for line in lines if EDITION_RE.search(line)), None)
    if edition and edition.group(1) != meta.date:
        meta.kind += f", ред. от {edition.group(1)}"
    elif edition:
        meta.kind += ", ред."
    if meta.kind.lower().startswith(("договор", "дополнительное соглашение", "соглашение", "спецификация")):
        seen: list[str] = []
        for line in lines:
            for party in PARTY_RE.findall(line):
                if party not in seen:
                    seen.append(party)
        meta.parties = seen
    lost = LOST_RE.match(lines[0]) if lines else None
    in_force = next((IN_FORCE_RE.search(line) for line in lines if IN_FORCE_RE.search(line)), None)
    if lost or re.search(r"утратил", rest, re.I):
        since = normalize_date(lost.group(1)) if lost and lost.group(1) else ""
        meta.status, meta.lost_force = "УТРАТИЛ СИЛУ" + (f" с {since}" if since else ""), True
    elif in_force:
        meta.status = f"действует с {in_force.group(1)}"
    parse_validity(meta, text)


def to_date(text: str) -> date | None:
    """«01.03.2025» или «1 марта 2025 г.» -> date; не распознано — None."""
    value = normalize_date(text or "")
    if not value:
        return None
    day, month, year = (int(x) for x in value.split("."))
    try:
        return date(year, month, day)
    except ValueError:
        return None


def parse_validity(meta: DocMeta, text: str) -> None:
    """Даты действия документа компании: с какой даты (редакция «действует с» или дата документа),
    до какой (утратил силу с / «действует до»), автопролонгация."""
    since = re.search(r"с\s+(\d{1,2}\.\d{1,2}\.\d{4})", meta.status)
    if meta.lost_force:
        meta.valid_to = since.group(1) if since else ""
        meta.valid_from = meta.date
    else:
        meta.valid_from = since.group(1) if since else meta.date
    until = VALID_TO_RE.search(text)
    if until and not meta.valid_to:
        meta.valid_to = normalize_date(until.group(1))
    meta.auto_renew = bool(AUTO_RENEW_RE.search(text))


def parse_changes(text: str, pattern: re.Pattern = CHANGE_RE) -> list[str]:
    """Нормы: даты изменений из пометок «… изменен(а) с <дата>», по возрастанию."""
    found = {to_date(m.group(1)) for m in pattern.finditer(text)}
    return [d.strftime("%d.%m.%Y") for d in sorted(x for x in found if x)]


def parse_metadata(name: str, text: str) -> DocMeta:
    group, rest = split_name(name)
    meta = DocMeta(category=LAW if is_law(group, text) else CORPORATE, group=group)
    if meta.category == LAW:
        parse_law(meta, rest, text)
        meta.changes = parse_changes(text)
        meta.article_changes = parse_changes(text, ARTICLE_CHANGE_RE)
    else:
        parse_corporate(meta, rest, text)
    return meta


def related_documents(metas: dict[int, DocMeta]) -> dict[int, list[int]]:
    """Связанные документы компании: договор <-> доп. соглашения и приложения к нему (по номеру в parent),
    редакции одного документа (одинаковые вид и номер, в том числе оба без номера: две редакции регламента).
    Разные договоры одного вида с разными номерами не связаны."""
    corporate = {i: m for i, m in metas.items() if m.category == CORPORATE}
    related: dict[int, list[int]] = {i: [] for i in corporate}
    for i, a in corporate.items():
        for j, b in corporate.items():
            if i == j:
                continue
            child = bool(b.number) and a.parent.endswith(f"№ {b.number}") or bool(a.number) and b.parent.endswith(f"№ {a.number}")
            edition = bool(a.kind) and a.kind == b.kind and a.number == b.number and not a.parent and not b.parent
            if child or edition:
                related[i].append(j)
    return {i: js for i, js in related.items() if js}
