import csv

import pytest

from bench.cases import load_cases, load_own


def write_csv(path, rows, value_col):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", value_col])
        writer.writerows(rows)


def test_own_cases_are_valid_and_cover_both_splits():
    cases, demo_meta = load_own()
    assert len(cases) >= 40
    assert {c.split for c in cases} == {"dev", "holdout"}
    assert all(c.origin == "own" for c in cases)
    assert set(demo_meta) == {str(i) for i in range(1, 19)}


def test_dialogue_keeps_line_breaks():
    cases, _ = load_own()
    dialogue = next(c for c in cases if c.id == "t13")
    assert dialogue.question.count("\n") == 2
    assert dialogue.question.splitlines()[-1].startswith("Пользователь:")


def test_demo_cases_get_prefix_and_meta(tmp_path):
    write_csv(tmp_path / "demo_questions.csv", [("1", "Вопрос?"), ("2", "Ещё?")], "question")
    write_csv(tmp_path / "demo_output.csv", [("1", "Эталон 1"), ("2", "Эталон 2")], "answer")
    cases = load_cases(tmp_path, split="all")
    demo = [c for c in cases if c.origin == "demo"]
    assert [c.id for c in demo] == ["d1", "d2"]
    assert demo[0].golden == "Эталон 1"
    assert demo[0].sources == ["А-08-2024"]  # из раздела demo в cases.yaml


def test_split_filter():
    dev = load_cases(split="dev")
    holdout = load_cases(split="holdout")
    assert dev and holdout
    assert not {c.id for c in dev} & {c.id for c in holdout}
    with pytest.raises(ValueError):
        load_cases(split="test")


def test_duplicate_ids_rejected(tmp_path):
    path = tmp_path / "cases.yaml"
    case = "{id: x, type: answer, split: dev, question: q, golden: g}"
    path.write_text(f"cases:\n  - {case}\n  - {case}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="повтор"):
        load_own(path)
