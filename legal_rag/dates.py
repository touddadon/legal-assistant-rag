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
# дата после «от» — реквизит документа («договор от 12.02.2024», «ред. от 01.03.2025»), а не дата вопроса
DOC_DATE_RE = re.compile(r"\bот\s*$", re.I)
MONTH_RE = re.compile(
    r"\b(январ\w*|феврал\w*|март\w*|апрел\w*|ма[йяе]|июн\w*|июл\w*|август\w*|сентябр\w*|октябр\w*|ноябр\w*|декабр\w*)"
    r"\s+(\d{4})\b",
    re.I,
)
YEAR_RE = re.compile(r"\b(?:в\s+)?(20\d\d)\s*(?:-?м\s+)?(?:год[уа]?|г\.)", re.I)
NOW_RE = re.compile(r"\b(?:сейчас|сегодня|на текущий момент|на данный момент|в настоящее время|действующ\w*|текущ\w*)\b", re.I)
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
    """Последняя по тексту дата: день, месяц или год; иначе «сейчас» -> сегодня."""
    found: list[tuple[int, Period]] = []
    taken: list[tuple[int, int]] = []  # уже разобранные куски текста

    def free(m: re.Match) -> bool:
        if DOC_DATE_RE.search(text[max(0, m.start() - 8) : m.start()]):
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
    if found:
        return max(found, key=lambda item: item[0])[1]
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
