"""Чтение questions.csv, запись и проверка submission.csv по регламенту."""

from __future__ import annotations

import csv
from pathlib import Path

MAX_ANSWER_CHARS = 10_000


def read_questions(path: Path) -> list[tuple[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"id", "question"} <= set(reader.fieldnames):
            raise ValueError(f"{path}: нужны колонки id и question, есть {reader.fieldnames}")
        rows = [(str(r["id"]).strip(), str(r["question"] or "").strip()) for r in reader]
    if not rows or any(not qid for qid, _ in rows):
        raise ValueError(f"{path}: нет вопросов или пустой id")
    return rows


def write_submission(path: Path, rows: list[tuple[str, str]]) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL, lineterminator="\n")
        writer.writerow(["id", "answer"])
        writer.writerows(rows)
    tmp.replace(path)  # атомарно: платформа не увидит полузаписанный файл


def validate_submission(path: Path, expected_ids: list[str]) -> list[str]:
    """Список нарушений формата; пустой список — файл корректен."""
    errors: list[str] = []
    with path.open(encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header != ["id", "answer"]:
            errors.append(f"заголовок должен быть id,answer, а не {header}")
        seen: set[str] = set()
        for line, row in enumerate(reader, 2):
            if len(row) != 2:
                errors.append(f"строка {line}: {len(row)} колонок вместо 2")
                continue
            qid, answer = row
            if qid in seen:
                errors.append(f"повтор id {qid}")
            seen.add(qid)
            if not answer.strip():
                errors.append(f"пустой ответ для id {qid}")
            if len(answer) > MAX_ANSWER_CHARS:
                errors.append(f"ответ для id {qid} длиннее {MAX_ANSWER_CHARS} символов")
    missing = [qid for qid in expected_ids if qid not in seen]
    extra = seen - set(expected_ids)
    if missing:
        errors.append(f"нет ответов для {len(missing)} id: {missing[:10]}")
    if extra:
        errors.append(f"лишние id: {sorted(extra)[:10]}")
    return errors
