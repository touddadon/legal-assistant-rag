"""Загрузка проверочных вопросов: наши из bench/cases.yaml + демо-вопросы организаторов из --demo-dir."""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

import yaml

CASES_PATH = Path(__file__).resolve().parent / "cases.yaml"
SPLITS = {"dev", "holdout"}
DEMO_QUESTIONS = "demo_questions.csv"
DEMO_ANSWERS = "demo_output.csv"


@dataclass
class Case:
    id: str
    type: str
    split: str
    question: str
    golden: str
    sources: list[str] = field(default_factory=list)
    excerpts: list[str] = field(default_factory=list)
    origin: str = "own"  # own — наш вопрос, demo — вопрос организаторов


def _text(value: object) -> str:
    """Убирает лишние пробелы; переносы строк (реплики диалога) сохраняет."""
    return "\n".join(" ".join(line.split()) for line in str(value or "").strip().splitlines())


def load_own(path: Path = CASES_PATH) -> tuple[list[Case], dict[str, dict]]:
    """Наши вопросы и метаданные демо-вопросов (тип и источники по id организаторов)."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cases = []
    for raw in data.get("cases") or []:
        cases.append(
            Case(
                id=str(raw["id"]),
                type=str(raw["type"]),
                split=str(raw.get("split", "dev")),
                question=_text(raw["question"]),
                golden=_text(raw["golden"]),
                sources=[str(s) for s in raw.get("sources") or []],
                excerpts=[str(s) for s in raw.get("excerpts") or []],
            )
        )
    demo_meta = {str(k): v or {} for k, v in (data.get("demo") or {}).items()}
    validate(cases)
    return cases, demo_meta


def _read_csv(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        value_col = [c for c in reader.fieldnames or [] if c != "id"][0]
        return {str(r["id"]).strip(): str(r[value_col] or "").strip() for r in reader}


def load_demo(demo_dir: Path, meta: dict[str, dict]) -> list[Case]:
    """Демо-вопросы и эталоны организаторов. id получают префикс d, чтобы не пересекаться с нашими."""
    questions = _read_csv(demo_dir / DEMO_QUESTIONS)
    answers = _read_csv(demo_dir / DEMO_ANSWERS)
    cases = []
    for qid, question in questions.items():
        if qid not in answers:
            raise ValueError(f"{DEMO_ANSWERS}: нет эталона для id {qid}")
        info = meta.get(qid, {})
        cases.append(
            Case(
                id=f"d{qid}",
                type=str(info.get("type", "demo")),
                split="dev",
                question=question,
                golden=answers[qid],
                sources=[str(s) for s in info.get("sources") or []],
                excerpts=[str(s) for s in info.get("excerpts") or []],
                origin="demo",
            )
        )
    return cases


def validate(cases: list[Case]) -> None:
    seen: set[str] = set()
    for case in cases:
        if case.id in seen:
            raise ValueError(f"повтор id {case.id}")
        seen.add(case.id)
        if case.split not in SPLITS:
            raise ValueError(f"{case.id}: split должен быть одним из {sorted(SPLITS)}, а не {case.split!r}")
        if not case.question or not case.golden or not case.type:
            raise ValueError(f"{case.id}: пустой question, golden или type")


def load_cases(demo_dir: Path | None = None, split: str = "dev", path: Path = CASES_PATH) -> list[Case]:
    """split: dev, holdout или all."""
    cases, demo_meta = load_own(path)
    if demo_dir is not None:
        cases = load_demo(demo_dir, demo_meta) + cases
    validate(cases)
    if split == "all":
        return cases
    if split not in SPLITS:
        raise ValueError(f"split: dev, holdout или all, а не {split!r}")
    return [c for c in cases if c.split == split]
