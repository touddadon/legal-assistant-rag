import time
import zipfile

from legal_rag.config import Settings
from legal_rag.decompose import COMPOSE_INSTRUCTION, PLANNER_PROMPT, SUB_ANSWER_INSTRUCTION, parse_sub_answer
from legal_rag.llm import LLMError
from legal_rag.pipeline import RAGPipeline

CONTRACT = "ДОГОВОР АРЕНДЫ № А-1\n1. Плата\n1.1. Арендная плата 450 000 рублей.\n2. Доступ\n2.1. Доступ круглосуточно."
PLAN_TWO = '{"subquestions": [{"q": "Какая арендная плата?"}, {"q": "Есть ли доступ ночью?", "depends_on_previous": true}]}'
PLAN_ONE = '{"subquestions": [{"q": "Какая арендная плата?"}]}'
SUB1 = '{"answer": "450 000 рублей (п. 1.1).", "status": "found", "citations": ["договор аренды № А-1, п. 1.1"]}'
SUB2 = '{"answer": "Сведений нет.", "status": "not_found", "citations": []}'


class ScriptedClient:
    """Отвечает по виду запроса: планировщик / подвопрос / сборка / обычная генерация."""

    def __init__(self, plan=PLAN_TWO, subs=(SUB1, SUB2), compose="Итог по частям.", single="Ответ целиком.", deadline=None):
        self.plan, self.subs, self.compose, self.single = plan, list(subs), compose, single
        self.deadline = deadline
        self.calls = []  # (kind, messages, max_tokens, extra)

    def embed(self, texts, model):
        raise LLMError("нет эмбеддера")

    def chat(self, messages, model, temperature, max_tokens, extra=None):
        user = messages[-1]["content"]
        if messages[0]["content"].startswith(PLANNER_PROMPT[:30]):
            kind = "plan"
        elif user.endswith(SUB_ANSWER_INSTRUCTION):
            kind = "sub"
        elif COMPOSE_INSTRUCTION in user:
            kind = "compose"
        else:
            kind = "single"
        self.calls.append((kind, messages, max_tokens, extra))
        item = {"plan": self.plan, "compose": self.compose, "single": self.single}.get(kind) if kind != "sub" else self.subs.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def kinds(self):
        return [k for k, *_ in self.calls]


def run(tmp_path, monkeypatch, client, **env):
    monkeypatch.setenv("RAG_DECOMPOSE", "1")
    monkeypatch.setenv("RAG_RERANK", "0")
    for name, value in env.items():
        monkeypatch.setenv(name, str(value))
    kb = tmp_path / "kb.zip"
    with zipfile.ZipFile(kb, "w") as archive:
        archive.writestr("документы__Договор аренды.txt", CONTRACT)
    pipeline = RAGPipeline(Settings(), client)
    pipeline.build(kb)
    return pipeline, pipeline.answer("Какая арендная плата и пускают ли ночью?")


def test_multi_part_question_is_answered_by_parts_and_composed(tmp_path, monkeypatch):
    client = ScriptedClient()
    pipeline, answer = run(tmp_path, monkeypatch, client)
    assert answer == "Итог по частям."
    assert client.kinds() == ["plan", "sub", "sub", "compose"]
    second = client.calls[2][1][-1]["content"]
    assert "Есть ли доступ ночью?" in second and "Известно из предыдущего шага: 450 000 рублей (п. 1.1)." in second
    compose = client.calls[3][1][-1]["content"]
    assert "Какая арендная плата и пускают ли ночью?" in compose  # сборщик видит исходный вопрос
    assert "договор аренды № А-1, п. 1.1" in compose and "в документах базы знаний ответа нет" in compose
    assert pipeline.decompose_stats == {"multi": 1} and pipeline.outcomes == {"decomposed": 1}


def test_simple_question_keeps_the_old_path(tmp_path, monkeypatch):
    client = ScriptedClient(plan=PLAN_ONE)
    pipeline, answer = run(tmp_path, monkeypatch, client)
    assert answer == "Ответ целиком." and client.kinds() == ["plan", "single"]
    assert pipeline.decompose_stats == {"single": 1}


def test_planner_gets_own_tokens_and_reasoning_effort(tmp_path, monkeypatch):
    client = ScriptedClient(plan=PLAN_ONE)
    run(tmp_path, monkeypatch, client, RAG_PLANNER_MAX_TOKENS=8192, RAG_PLANNER_REASONING_EFFORT="low")
    _, _, max_tokens, extra = client.calls[0]
    assert max_tokens == 8192 and extra == {"reasoning_effort": "low"}
    client = ScriptedClient(plan=PLAN_ONE)
    run(tmp_path, monkeypatch, client, RAG_PLANNER_REASONING_EFFORT="default")
    assert client.calls[0][3] is None


def test_failures_fall_back_to_the_old_path(tmp_path, monkeypatch):
    for client, stat in (
        (ScriptedClient(plan=LLMError("тайм-аут")), "plan_failed"),
        (ScriptedClient(plan="не JSON"), "plan_failed"),
        (ScriptedClient(subs=(SUB1, LLMError("тайм-аут"))), "fallback"),
        (ScriptedClient(compose=LLMError("тайм-аут")), "fallback"),
    ):
        pipeline, answer = run(tmp_path, monkeypatch, client)
        assert answer == "Ответ целиком." and client.kinds()[-1] == "single"
        assert pipeline.decompose_stats == {stat: 1}


def test_no_decomposition_close_to_deadline_or_when_off(tmp_path, monkeypatch):
    client = ScriptedClient(deadline=time.monotonic() + 100)
    pipeline, answer = run(tmp_path, monkeypatch, client, RAG_DECOMPOSE_RESERVE_SEC=300)
    assert client.kinds() == ["single"] and pipeline.decompose_stats == {"no_time": 1}
    client = ScriptedClient()
    pipeline, _ = run(tmp_path, monkeypatch, client, RAG_DECOMPOSE=0)
    assert client.kinds() == ["single"] and not pipeline.decompose_stats


def test_sub_question_retrieval_uses_its_own_size(tmp_path, monkeypatch):
    client = ScriptedClient(plan=PLAN_ONE)
    pipeline, _ = run(tmp_path, monkeypatch, client)
    assert len(pipeline.retrieve("арендная плата доступ", keep=1)) == 1


def test_parse_sub_answer_falls_back_to_text():
    sub = parse_sub_answer(SUB1)
    assert sub.status == "found" and sub.citations == ["договор аренды № А-1, п. 1.1"]
    plain = parse_sub_answer("Просто текст.")
    assert plain.answer == "Просто текст." and plain.status == "unknown" and not plain.citations
    assert parse_sub_answer('{"answer": "x", "status": "weird"}').status == "unknown"
