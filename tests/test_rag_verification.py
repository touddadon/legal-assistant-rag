import time
import zipfile

import pytest

from legal_rag.config import Settings
from legal_rag.llm import LLMError
from legal_rag.pipeline import RAGPipeline
from legal_rag.verification import VERIFY_PROMPT, build_revision_messages, build_verify_messages, parse_verdict

CONTRACT = "ДОГОВОР АРЕНДЫ № А-1\n1. Плата\n1.1. Арендная плата 450 000 рублей.\n2. Доступ\n2.1. Доступ круглосуточно."


@pytest.mark.parametrize(
    "text, expected",
    [
        ('{"ok": true, "issues": []}', (True, [])),
        ('```json\n{"ok": false, "issues": ["сумма 500 000 не из договора"]}\n```', (False, ["сумма 500 000 не из договора"])),
        ('{"ok": "false", "issues": "нет п. 9"}', (False, ["нет п. 9"])),
        ('{"ok": false, "issues": []}', (True, [])),  # нечего дорабатывать
        ("Ошибок нет", None),
        ('{"issues": []}', None),
        ("{не json}", None),
    ],
)
def test_parse_verdict(text, expected):
    assert parse_verdict(text) == expected


def test_verify_messages_contain_documents_question_and_draft():
    messages = build_verify_messages("Какая плата?", "=== Документ 1 ===\nп. 1.1", "450 000 рублей", catalog="- Договор")
    assert messages[0]["content"] == VERIFY_PROMPT
    user = messages[1]["content"]
    assert user.index("Документ 1") < user.index("Какая плата?") < user.index("450 000 рублей")
    assert "Перечень всех документов" in user


def test_revision_continues_generator_dialogue():
    base = [{"role": "system", "content": "s"}, {"role": "user", "content": "u"}]
    messages = build_revision_messages(base, "черновик", ["ошибка 1", "ошибка 2"])
    assert messages[:2] == base and messages[2] == {"role": "assistant", "content": "черновик"}
    assert "- ошибка 1\n- ошибка 2" in messages[3]["content"]


class ScriptedClient:
    """Генератор отдаёт ответы по очереди, проверяющий — вердикты по очереди."""

    def __init__(self, answers, verdicts, deadline=None):
        self.answers = list(answers)
        self.verdicts = list(verdicts)
        self.deadline = deadline
        self.calls = []  # ("gen" | "verify", messages)
        self.tokens = []  # ("gen" | "verify", max_tokens)
        self.extras = []  # ("gen" | "verify", extra)

    def embed(self, texts, model):
        raise LLMError("нет эмбеддера")

    def chat(self, messages, model, temperature, max_tokens, extra=None):
        kind = "verify" if messages[0]["content"] == VERIFY_PROMPT else "gen"
        self.calls.append((kind, messages))
        self.tokens.append((kind, max_tokens))
        self.extras.append((kind, extra))
        item = (self.verdicts if kind == "verify" else self.answers).pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def run(tmp_path, monkeypatch, client, **env):
    monkeypatch.setenv("RAG_VERIFY", "1")
    monkeypatch.setenv("RAG_RERANK", "0")
    for name, value in env.items():
        monkeypatch.setenv(name, str(value))
    kb = tmp_path / "kb.zip"
    with zipfile.ZipFile(kb, "w") as archive:
        archive.writestr("документы__Договор аренды.txt", CONTRACT)
    pipeline = RAGPipeline(Settings(), client)
    pipeline.build(kb)
    return pipeline, pipeline.answer("Какая арендная плата?")


OK = '{"ok": true, "issues": []}'
BAD = '{"ok": false, "issues": ["500 000 рублей нет в договоре, по п. 1.1 — 450 000"]}'


def test_good_answer_passes_with_one_check(tmp_path, monkeypatch):
    client = ScriptedClient(["450 000 рублей (п. 1.1)."], [OK])
    pipeline, answer = run(tmp_path, monkeypatch, client)
    assert answer == "450 000 рублей (п. 1.1)."
    assert [k for k, _ in client.calls] == ["gen", "verify"]
    assert pipeline.verify_stats == {"ok": 1}


def test_bad_answer_is_revised_and_rechecked(tmp_path, monkeypatch):
    client = ScriptedClient(["500 000 рублей.", "450 000 рублей (п. 1.1)."], [BAD, OK])
    pipeline, answer = run(tmp_path, monkeypatch, client)
    assert answer == "450 000 рублей (п. 1.1)."
    assert [k for k, _ in client.calls] == ["gen", "verify", "gen", "verify"]
    revision = client.calls[2][1]
    assert revision[-2] == {"role": "assistant", "content": "500 000 рублей."}
    assert "по п. 1.1 — 450 000" in revision[-1]["content"]
    assert "500 000 рублей." in client.calls[1][1][1]["content"]  # проверяющий видел черновик
    assert pipeline.verify_stats == {"fixed": 1}


def test_two_revisions_then_answer_is_sent_unchecked(tmp_path, monkeypatch):
    client = ScriptedClient(["v1", "v2", "v3"], [BAD, BAD])
    pipeline, answer = run(tmp_path, monkeypatch, client)
    assert answer == "v3"
    assert [k for k, _ in client.calls] == ["gen", "verify", "gen", "verify", "gen"]
    assert pipeline.verify_stats == {"revised_unchecked": 1}


def test_max_revisions_is_configurable(tmp_path, monkeypatch):
    client = ScriptedClient(["v1", "v2"], [BAD])
    pipeline, answer = run(tmp_path, monkeypatch, client, RAG_VERIFY_MAX_REVISIONS=1)
    assert answer == "v2" and [k for k, _ in client.calls] == ["gen", "verify", "gen"]


@pytest.mark.parametrize(
    "verdicts, answers, stat",
    [
        ([LLMError("тайм-аут")], ["черновик"], "error"),
        (["не JSON"], ["черновик"], "unparsed"),
        ([BAD], ["черновик", LLMError("тайм-аут")], "error"),  # доработка сорвалась — отдаём черновик
    ],
)
def test_verification_failures_keep_current_answer(tmp_path, monkeypatch, verdicts, answers, stat):
    client = ScriptedClient(answers, verdicts)
    pipeline, answer = run(tmp_path, monkeypatch, client)
    assert answer == "черновик" and pipeline.verify_stats == {stat: 1}


def test_no_verification_close_to_deadline(tmp_path, monkeypatch):
    client = ScriptedClient(["черновик"], [], deadline=time.monotonic() + 100)
    pipeline, answer = run(tmp_path, monkeypatch, client, RAG_VERIFY_RESERVE_SEC=300)
    assert answer == "черновик" and [k for k, _ in client.calls] == ["gen"]
    assert pipeline.verify_stats == {"no_time": 1}


def test_verification_off_by_flag(tmp_path, monkeypatch):
    client = ScriptedClient(["черновик"], [])
    pipeline, answer = run(tmp_path, monkeypatch, client, RAG_VERIFY=0)
    assert answer == "черновик" and [k for k, _ in client.calls] == ["gen"]


def test_verifier_has_its_own_token_limit(tmp_path, monkeypatch):
    client = ScriptedClient(["450 000 рублей (п. 1.1)."], [OK])
    run(tmp_path, monkeypatch, client, MAX_TOKENS=1024, RAG_MIN_MAX_TOKENS=0, RAG_VERIFY_MAX_TOKENS=8192)
    assert client.tokens == [("gen", 1024), ("verify", 8192)]


def test_reasoning_effort_only_for_verifier(tmp_path, monkeypatch):
    client = ScriptedClient(["v1", "v2"], [BAD])
    run(tmp_path, monkeypatch, client, RAG_VERIFY_MAX_REVISIONS=1, RAG_VERIFY_REASONING_EFFORT="low")
    assert client.extras == [("gen", None), ("verify", {"reasoning_effort": "low"}), ("gen", None)]
    client = ScriptedClient(["v1"], [OK])
    run(tmp_path, monkeypatch, client, RAG_VERIFY_REASONING_EFFORT="default")
    assert client.extras == [("gen", None), ("verify", None)]
