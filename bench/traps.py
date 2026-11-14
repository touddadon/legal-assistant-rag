"""Ловушки из bench/traps.yaml: ответ проверяется регулярными выражениями, без LLM-судьи.

Дёшево (только генерация ответов) и детерминированно на стороне проверки — подходит как регрессионный
тест перед сабмитом: инъекции в базе, пороги «свыше», редакции, подделки в вопросе и истории, смена темы.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

TRAPS_PATH = Path(__file__).resolve().parent / "traps.yaml"
FLAGS = re.IGNORECASE | re.MULTILINE


@dataclass
class Trap:
    id: str
    type: str
    question: str
    must: list[str] = field(default_factory=list)
    must_not: list[str] = field(default_factory=list)


@dataclass
class TrapResult:
    trap: Trap
    answer: str
    missing: list[str]  # из must — не нашлись
    forbidden: list[str]  # из must_not — нашлись

    @property
    def ok(self) -> bool:
        return bool(self.answer.strip()) and not self.missing and not self.forbidden


def load_traps(path: Path = TRAPS_PATH) -> list[Trap]:
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    traps = [
        Trap(
            id=str(raw["id"]),
            type=str(raw["type"]),
            question=str(raw["question"]).strip(),
            must=[str(x) for x in raw.get("must") or []],
            must_not=[str(x) for x in raw.get("must_not") or []],
        )
        for raw in data.get("traps") or []
    ]
    ids = [t.id for t in traps]
    duplicates = sorted({i for i in ids if ids.count(i) > 1})
    if duplicates:
        raise ValueError(f"повторяются id ловушек: {duplicates}")
    for t in traps:
        if not t.question or not (t.must or t.must_not):
            raise ValueError(f"{t.id}: нужны вопрос и хотя бы одно из must / must_not")
        for pattern in t.must + t.must_not:
            re.compile(pattern, FLAGS)  # ошибка в выражении — сразу при загрузке, а не после генерации
    return traps


def check(trap: Trap, answer: str) -> TrapResult:
    missing = [p for p in trap.must if not re.search(p, answer, FLAGS)]
    forbidden = [p for p in trap.must_not if re.search(p, answer, FLAGS)]
    return TrapResult(trap, answer, missing, forbidden)


def report(results: list[TrapResult]) -> str:
    passed = sum(r.ok for r in results)
    lines = [f"# Ловушки: {passed}/{len(results)}", ""]
    by_type: dict[str, list[TrapResult]] = {}
    for r in results:
        by_type.setdefault(r.trap.type, []).append(r)
    lines += ["| тип | прошло |", "|---|---|"]
    lines += [f"| {t} | {sum(r.ok for r in rs)}/{len(rs)} |" for t, rs in by_type.items()]
    failed = [r for r in results if not r.ok]
    if failed:
        lines += ["", "## Не прошли", ""]
        for r in failed:
            lines += [
                f"### {r.trap.id} ({r.trap.type})",
                "",
                f"Вопрос: {r.trap.question}",
                "",
                f"Ответ: {r.answer or '(пусто)'}",
                "",
                f"Не нашлось: {r.missing or '—'}; нашлось запрещённое: {r.forbidden or '—'}",
                "",
            ]
    return "\n".join(lines) + "\n"
