"""Дата вопроса и пометки о действии документов на эту дату — без LLM.

Модель плохо считает даты редакций сама (без рассуждений t06 падал до 0), поэтому пайплайн вычисляет,
действовал ли документ на дату вопроса, и подписывает это в заголовке блока контекста.
"""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date

from .metadata import CORPORATE, DocMeta, to_date

MONTH_STEMS = {
    "январ": 1, "феврал": 2, "март": 3, "апрел": 4, "ма": 5, "июн": 6,
    "июл": 7, "август": 8, "сентябр": 9, "октябр": 10, "ноябр": 11, "декабр": 12,
}
MONTH_NAMES = ["", "январь", "февраль", "март", "апрель", "май", "июнь", "июль", "август", "сентябрь", "октябрь", "ноябрь", "декабрь"]
DAY_RE = re.compile(
    r"\b\d{1,2}\.\d{1,2}\.\d{4}\b"
    r"|\b\d{1,2}\s+(?:января|февраля|марта|апреля|мая|июня|июля|августа|сентября|октября|ноября|декабря)\s+\d{4}\b",
    re.I,
)
# дата после «от» / «до» — реквизит или срок документа («договор от 12.02.2024», «действует до конца 2024 года»),
# а не дата, на которую задан вопрос
DOC_DATE_RE = re.compile(r"\b(?:от|до)\s+(?:(?:конца|начала|середины)\s+)?(?:в\s+)?$", re.I)
MONTH_RE = re.compile(
    r"\b(январ\w*|феврал\w*|март\w*|апрел\w*|ма[йяе]|июн\w*|июл\w*|август\w*|сентябр\w*|октябр\w*|ноябр\w*|декабр\w*)"
    r"\s+(\d{4})\b",
    re.I,
)
YEAR_RE = re.compile(r"\b(?:в\s+)?(20\d\d)\s*(?:-?м\s+)?(?:год[уа]?|г\.)", re.I)
# явный вопрос «на сейчас» важнее дат в том же вопросе: дат-предпосылок («ещё действует? он же был до 2024 года»)
# и дат-предметов («изменения с 1 марта 2027 года уже действуют?»)
STRONG_NOW_RE = re.compile(
    r"\b(?:сейчас|сегодня|на текущий момент|на данный момент|в настоящее время|по-прежнему"
    r"|(?:ещё|еще|уже)\s+(?:действ|вступ|примен)\w*|(?:действу|вступ|примен)\w*\s+ли)\b",
    re.I,
)
NOW_RE = re.compile(r"\b(?:действующ\w*|текущ\w*)\b", re.I)
TURN_RE = re.compile(r"^(Пользователь|Ассистент):\s*", re.M)


@dataclass
class Period:
    start: date
    end: date
    text: str  # как в вопросе: «январь 2025», «01.03.2025», «2024 год», «сегодня»

    @property
    def label(self) -> str:
        if self.start == self.end:
            return self.start.strftime("%d.%m.%Y")
        return f"{self.text} ({self.start.strftime('%d.%m.%Y')}–{self.end.strftime('%d.%m.%Y')})"


def _month_number(word: str) -> int:
    word = word.lower()
    return next(n for stem, n in MONTH_STEMS.items() if word.startswith(stem))


def _find(text: str, today: date) -> Period | None:
    """«Сейчас» / «ещё действует» -> сегодня; иначе последняя по тексту дата (день, месяц, год);
    иначе «действующий» -> сегодня."""
    if STRONG_NOW_RE.search(text):
        return Period(today, today, "сегодня")
    found: list[tuple[int, Period]] = []
    taken: list[tuple[int, int]] = []  # уже разобранные куски текста

    def free(m: re.Match) -> bool:
        if DOC_DATE_RE.search(text[max(0, m.start() - 24) : m.start()]):
            taken.append(m.span())
            return False
        return not any(a <= m.start() < b for a, b in taken)

    for m in DAY_RE.finditer(text):
        d = to_date(m.group(0))
        if free(m) and d:
            taken.append(m.span())
            found.append((m.start(), Period(d, d, d.strftime("%d.%m.%Y"))))
    for m in MONTH_RE.finditer(text):
        if not free(m):
            continue
        month, year = _month_number(m.group(1)), int(m.group(2))
        last = calendar.monthrange(year, month)[1]
        taken.append(m.span())
        found.append((m.start(), Period(date(year, month, 1), date(year, month, last), f"{MONTH_NAMES[month]} {year}")))
    for m in YEAR_RE.finditer(text):
        if not free(m):
            continue
        year = int(m.group(1))
        found.append((m.start(), Period(date(year, 1, 1), date(year, 12, 31), f"{year} год")))
    if len(found) == 1:
        return found[0][1]
    if found:
        # несколько дат в одной реплике («подписали в январе 2025… перепишем на март 2025») — весь промежуток:
        # пометки покажут, что менялось внутри него, а сопоставит с фактами вопроса модель
        ordered = [p for _, p in sorted(found, key=lambda item: item[0])]
        start, end = min(p.start for p in ordered), max(p.end for p in ordered)
        if all(p.start == start and p.end == end for p in ordered):
            return ordered[0]  # одна и та же дата несколько раз
        return Period(start, end, f"{ordered[0].text} — {ordered[-1].text}")
    if NOW_RE.search(text):
        return Period(today, today, "сегодня")
    return None


def question_period(question: str, today: date | None = None) -> Period | None:
    """Дата, на которую задан вопрос: из последней реплики пользователя, затем из его прошлых реплик
    (реплики ассистента не смотрим — в них даты документов). None — дата не указана."""
    today = today or date.today()
    parts = TURN_RE.split(question.strip())
    if len(parts) > 1:
        turns = [parts[i + 1] for i in range(1, len(parts) - 1, 2) if parts[i] == "Пользователь"]
    else:
        turns = [question]
    for turn in reversed(turns):
        period = _find(turn, today)
        if period:
            return period
    return None


def _fmt(d: date) -> str:
    return d.strftime("%d.%m.%Y")


def document_note(meta: DocMeta, period: Period | None, today: date | None = None) -> str:
    """Пометка о действии документа на дату вопроса (пусто — сказать нечего).
    Без даты в вопросе: только будущие изменения норм (текст может их уже включать)."""
    today = today or date.today()
    if meta.category == CORPORATE:
        if period is None:
            return ""
        vf, vt = to_date(meta.valid_from), to_date(meta.valid_to)
        on = f"на {period.label}"
        if vf and period.end < vf:
            return f"{on} ещё не действовал: действует с {meta.valid_from}"
        if vt and meta.lost_force and period.start >= vt:
            return f"{on} уже не действовал: утратил силу с {meta.valid_to}"
        if vt and meta.lost_force and period.start < vt <= period.end:
            return f"действовал только до {meta.valid_to} (утратил силу в течение периода {period.text})"
        if vf and period.start < vf <= period.end:
            return f"вступил в силу в течение периода {period.text}: действует с {meta.valid_from}"
        if vt and not meta.lost_force and period.start > vt:
            if meta.auto_renew:
                return f"срок действия был до {meta.valid_to}, договор продлевается автоматически"
            return f"{on} срок действия уже истёк ({meta.valid_to})"
        return f"{on} действовал" if vf else ""
    changes = [d for d in (to_date(c) for c in meta.changes) if d]
    whole = [d for d in (to_date(c) for c in meta.article_changes) if d]
    as_of = f" (текст — по состоянию на {meta.as_of})" if meta.as_of else ""
    parts = []
    future = [c for c in changes if c > today]
    if future:
        parts.append(
            f"изменения с {', '.join(_fmt(c) for c in future)} ещё не вступили в силу (сегодня {_fmt(today)}), "
            "но текст ниже может их уже включать"
        )
    if period is not None and period.start < today:
        whole_after = [c for c in whole if period.start < c <= today]
        after = [c for c in changes if period.start < c <= today and c not in whole_after]
        if whole_after:
            parts.append(
                f"статья изменена с {', '.join(_fmt(c) for c in whole_after)}, после начала периода {period.text}{as_of}: "
                f"редакции, действовавшей на {period.text}, в базе нет"
            )
        elif after:
            parts.append(
                f"после начала периода {period.text} менялись отдельные пункты ({', '.join(_fmt(c) for c in after)}){as_of}: "
                "если у нужного пункта есть пометка об изменении после этой даты, его прежней редакции в базе нет"
            )
    return "; ".join(parts)


DATE_RULE = """

Сегодня {today}. «Сейчас», «действующий», «на сегодня» в вопросе означают эту дату. Если вопрос задан
на другую дату или период, применяй документы и редакции, действовавшие тогда. Пометки «Даты:» под заголовками
документов вычислены по датам самих документов — опирайся на них, а не пересчитывай."""
