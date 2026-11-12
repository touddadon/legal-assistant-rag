import csv
import sys
import zipfile

import pytest

import solution
from legal_rag.llm import LLMError
from legal_rag.prompting import FALLBACK_ANSWER
from legal_rag.submission import read_questions, validate_submission, write_submission


@pytest.fixture(autouse=True)
def no_reranker(monkeypatch):
    """Реранкера у фейкового прокси нет; без этого проба на старте ждала бы сетевых повторов."""
    monkeypatch.setattr(solution.LLMClient, "rerank", lambda self, *a, **k: (_ for _ in ()).throw(LLMError("нет реранкера", status=404)))


@pytest.fixture
def data_dir(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    with (data / "questions.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "question"])
        writer.writerow(["1", "Какая арендная плата?"])
        writer.writerow(["2", "Пользователь: привет\nАссистент: здравствуйте\nПользователь: а плата, \"кавычки\"?"])
    with zipfile.ZipFile(data / "knowledge-base.zip", "w") as archive:
        archive.writestr("документы__Договор.txt", "1. Плата\n1.1. Арендная плата 450 000 рублей.")
    return data


def test_write_and_validate_roundtrip(tmp_path):
    path = tmp_path / "s.csv"
    write_submission(path, [("1", 'ответ, с "кавычками"\nи переносом'), ("2", "ok")])
    assert validate_submission(path, ["1", "2"]) == []
    assert validate_submission(path, ["1", "2", "3"]) == ["нет ответов для 1 id: ['3']"]


def test_validate_catches_empty_and_duplicates(tmp_path):
    path = tmp_path / "s.csv"
    write_submission(path, [("1", " "), ("1", "x")])
    errors = validate_submission(path, ["1"])
    assert any("пустой" in e for e in errors) and any("повтор" in e for e in errors)


def test_read_questions_requires_columns(tmp_path):
    path = tmp_path / "q.csv"
    path.write_text("a,b\n1,2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        read_questions(path)


def test_solution_end_to_end_with_fake_llm(data_dir, tmp_path, monkeypatch):
    def fake_chat(self, messages, model, temperature, max_tokens, **kwargs):
        if "кавычки" in messages[1]["content"]:
            raise RuntimeError("модель упала")
        return "Арендная плата — 450 000 рублей (п. 1.1)."

    monkeypatch.setattr(solution.LLMClient, "chat", fake_chat)
    monkeypatch.setattr(solution.LLMClient, "embed", lambda self, texts, model: (_ for _ in ()).throw(RuntimeError("no")))
    monkeypatch.setenv("LLM_BASE_URL", "http://fake/v1")
    output = tmp_path / "submission.csv"
    monkeypatch.setattr(sys, "argv", ["solution.py", "--data-dir", str(data_dir), "--output", str(output)])

    assert solution.main() == 0
    with output.open(encoding="utf-8", newline="") as f:
        rows = list(csv.reader(f))
    assert rows == [["id", "answer"], ["1", "Арендная плата — 450 000 рублей (п. 1.1)."], ["2", FALLBACK_ANSWER]]


def test_sample_is_reproducible(data_dir, tmp_path, monkeypatch):
    monkeypatch.setattr(solution.LLMClient, "chat", lambda self, *a, **k: "ok")
    monkeypatch.setattr(solution.LLMClient, "embed", lambda self, texts, model: (_ for _ in ()).throw(RuntimeError("no")))
    monkeypatch.setenv("LLM_BASE_URL", "http://fake/v1")
    ids = []
    for _ in range(2):
        output = tmp_path / "s.csv"
        argv = ["solution.py", "--data-dir", str(data_dir), "--output", str(output), "--sample", "1", "--seed", "7"]
        monkeypatch.setattr(sys, "argv", argv)
        solution.main()
        with output.open(encoding="utf-8", newline="") as f:
            ids.append([row[0] for row in csv.reader(f)][1:])
    assert ids[0] == ids[1] and len(ids[0]) == 1
