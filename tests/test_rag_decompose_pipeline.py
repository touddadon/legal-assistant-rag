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
        elif user.startswith("Проверка нашла в твоём ответе"):
            kind = "retry"
        elif SUB_ANSWER_INSTRUCTION in user:
            kind = "sub"
        elif COMPOSE_INSTRUCTION in user:
            kind = "compose"
        else:
            kind = "single"
        self.calls.append((kind, messages, max_tokens, extra))
        if kind == "retry" and SUB_ANSWER_INSTRUCTION not in messages[1]["content"]:
            item = self.single  # повтор обычного ответа после проверки ссылок
        else:
            item = self.subs.pop(0) if kind in ("sub", "retry") else {"plan": self.plan, "compose": self.compose, "single": self.single}[kind]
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
    assert pipeline.decompose_stats == {"multi": 1, "cite_ok": 2} and pipeline.outcomes == {"decomposed": 1}


def test_simple_question_keeps_the_old_path(tmp_path, monkeypatch):
    client = ScriptedClient(plan=PLAN_ONE)
    pipeline, answer = run(tmp_path, monkeypatch, client)
    assert answer == "Ответ целиком." and client.kinds() == ["plan", "single"]
    assert pipeline.decompose_stats["single"] == 1 and "multi" not in pipeline.decompose_stats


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
        (ScriptedClient(plan=RuntimeError("что угодно")), "plan_failed"),
        (ScriptedClient(subs=(SUB1, LLMError("тайм-аут"))), "fallback"),
        (ScriptedClient(compose=LLMError("тайм-аут")), "fallback"),
    ):
        pipeline, answer = run(tmp_path, monkeypatch, client)
        assert answer == "Ответ целиком." and client.kinds()[-1] == "single"
        assert pipeline.decompose_stats[stat] == 1 and not {"multi", "single"} & set(pipeline.decompose_stats)


def test_no_decomposition_close_to_deadline_or_when_off(tmp_path, monkeypatch):
    client = ScriptedClient(deadline=time.monotonic() + 100)
    pipeline, answer = run(tmp_path, monkeypatch, client, RAG_DECOMPOSE_RESERVE_SEC=300)
    assert client.kinds() == ["single"] and pipeline.decompose_stats["no_time"] == 1
    client = ScriptedClient()
    pipeline, _ = run(tmp_path, monkeypatch, client, RAG_DECOMPOSE=0)
    assert client.kinds() == ["single"] and not {"single", "multi", "plan_failed"} & set(pipeline.decompose_stats)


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


BAD = '{"answer": "Ночью пускают (п. 7.4).", "status": "found", "citations": ["договор № Б-9, п. 7.4"]}'
GOOD = '{"answer": "Доступ круглосуточно (п. 2.1).", "status": "found", "citations": ["договор аренды № А-1, п. 2.1"]}'


def test_unsupported_citation_is_retried_once(tmp_path, monkeypatch):
    client = ScriptedClient(subs=(SUB1, BAD, GOOD))
    pipeline, answer = run(tmp_path, monkeypatch, client)
    assert client.kinds() == ["plan", "sub", "sub", "retry", "compose"]
    retry = client.calls[3][1]
    assert retry[-2]["role"] == "assistant" and "Ночью пускают (п. 7.4)." in retry[-2]["content"]  # модель видит черновик
    assert "- № Б-9: нет ни в приведённых документах" in retry[-1]["content"] and "- п. 7.4" in retry[-1]["content"]
    assert retry[:-2] == client.calls[2][1]  # продолжение того же диалога
    compose = client.calls[4][1][-1]["content"]
    assert "Доступ круглосуточно (п. 2.1)." in compose and "7.4" not in compose
    assert pipeline.decompose_stats == {"multi": 1, "cite_ok": 1, "cite_fixed": 1}


def test_still_unsupported_answer_is_marked_for_composer(tmp_path, monkeypatch):
    client = ScriptedClient(subs=(SUB1, BAD, BAD))
    pipeline, _ = run(tmp_path, monkeypatch, client)
    compose = client.calls[-1][1][-1]["content"]
    assert "подтверждённого ответа на эту часть в документах базы знаний нет" in compose
    assert "7.4" not in compose and "Б-9" not in compose  # выдуманные номера сборщик не видит
    assert pipeline.decompose_stats["cite_unverified"] == 1


def test_citation_check_can_be_turned_off(tmp_path, monkeypatch):
    client = ScriptedClient(subs=(SUB1, BAD))
    pipeline, _ = run(tmp_path, monkeypatch, client, RAG_DECOMPOSE_CHECK=0)
    assert client.kinds() == ["plan", "sub", "sub", "compose"] and "cite_ok" not in pipeline.decompose_stats


def test_find_unsupported_examples():
    from legal_rag.decompose import SubAnswer, find_unsupported

    ctx = (
        "=== Документ 1: Договор аренды № А-08/2024 ===\n3.1. Плата 450 000 рублей.\n"
        "=== Документ 2: НК РФ, ст. 164 ===\nСтатья 164.\n3. Ставка 22 процента.\nсогласно ч. 2 ст. 6"
    )
    assert find_unsupported(SubAnswer("450 000 рублей (договор № А-08/2024, п. 3.1)"), ctx) == []
    assert find_unsupported(SubAnswer("22% (НК РФ, ст. 164, п. 3); ч. 2 ст. 6"), ctx) == []
    assert find_unsupported(SubAnswer("по ст. 196 ГК РФ, п. 7.4"), ctx) == ["ст. 196", "п. 7.4", "ГК РФ"]
    assert find_unsupported(SubAnswer("x", citations=["договор № П-17/2024, п. 3.10"]), ctx) == ["№ П-17/2024", "п. 3.10"]


def test_find_unsupported_acts_codes_and_clause_in_own_document():
    from legal_rag.decompose import SubAnswer, find_unsupported

    ctx = (
        "=== Документ 1: Договор аренды № А-08/2024 ===\n3.1. Плата 450 000 рублей.\n"
        "=== Документ 2: Договор поставки № П-17/2024 ===\n2.1. Цена включает доставку.\n"
        "=== Документ 3: НК РФ, ст. 164 «Налоговые ставки» ===\nСтатья 164.\n3. Ставка 22 процента.\n"
    )
    catalog = "- НК РФ, ст. 164\n- ТК РФ, ст. 70\n- 152-ФЗ, ст. 9"
    check = lambda answer, citations=(): find_unsupported(SubAnswer(answer, citations=list(citations)), ctx, catalog)  # noqa: E731
    assert check("размер — по 255-ФЗ") == ["255-ФЗ"]  # закона нет ни в контексте, ни в перечне
    assert check("по 152-ФЗ") == []  # есть в перечне
    assert check("по Гражданскому кодексу") == ["Гражданскому кодекс"]
    assert check("22% (Налоговый кодекс)") == []  # «НК РФ» есть, полное название — тот же кодекс
    assert check("x", ["договор № А-08/2024, п. 3.1"]) == []
    assert check("x", ["договор № П-17/2024, п. 3.1"]) == ["п. 3.1 (П-17/2024)"]  # пункт есть, но в другом договоре
    assert check("x", ["НК РФ, ст. 164, п. 3"]) == []
    assert check("x", ["НК РФ, ст. 164, п. 6"]) == ["п. 6"]  # пункта нет во всём контексте — отмечен один раз


def test_describe_problems_explains_each_reference():
    from legal_rag.decompose import describe_problems

    text = describe_problems(["255-ФЗ", "п. 3.1 (П-17/2024)"])
    assert "- 255-ФЗ: нет ни в приведённых документах, ни в перечне базы знаний" in text
    assert "- п. 3.1: в тексте документа П-17/2024 такого пункта нет (возможно, он из другого документа)" in text


def test_composed_answer_with_invented_reference_falls_back(tmp_path, monkeypatch):
    client = ScriptedClient(compose="Плата 450 000 рублей (п. 1.1), ночью — по ст. 196 ГК РФ.")
    pipeline, answer = run(tmp_path, monkeypatch, client)
    assert answer == "Ответ целиком." and client.kinds()[-2:] == ["compose", "single"]
    assert pipeline.decompose_stats["compose_unsupported"] == 1 and pipeline.decompose_stats["fallback"] == 1


def test_composed_answer_with_known_references_is_kept(tmp_path, monkeypatch):
    client = ScriptedClient(compose="Плата 450 000 рублей (договор аренды № А-1, п. 1.1).")
    pipeline, answer = run(tmp_path, monkeypatch, client)
    assert answer == "Плата 450 000 рублей (договор аренды № А-1, п. 1.1)." and "compose_unsupported" not in pipeline.decompose_stats


def test_catalog_documents_may_be_mentioned_and_chapters_are_checked():
    from legal_rag.decompose import SubAnswer, find_unsupported

    ctx = "=== Документ 1: НК РФ, ст. 284 ===\nСтатья 284.\n1. Ставка 25 процентов."
    catalog = "- Договор аренды № А-08/2024\n- ТК РФ, ст. 59\n- НК РФ, ст. 284"
    check = lambda answer: find_unsupported(SubAnswer(answer), ctx, catalog)  # noqa: E731
    assert check("в базе есть договор № А-08/2024 и ТК РФ, ст. 59") == []  # упоминание документов из перечня
    assert check("25% (НК РФ, ст. 284, п. 1)") == []
    assert check("25% (глава 25 НК РФ, ст. 284)") == ["глава 25"]
    assert check("по договору № П-17/2024") == ["№ П-17/2024"]  # нет ни в контексте, ни в перечне


def test_decomposed_parts_and_composer_get_dates(tmp_path, monkeypatch):
    client = ScriptedClient()
    kb = tmp_path / "kb.zip"
    with zipfile.ZipFile(kb, "w") as archive:
        archive.writestr(
            "документы__Регламент ред 2023.txt",
            "РЕДАКЦИЯ УТРАТИЛА СИЛУ с 01.03.2025\nРЕГЛАМЕНТ СОГЛАСОВАНИЯ ДОГОВОРОВ\nРедакция от 10.01.2023\n"
            "2.3. Договоры свыше 1 000 000 рублей согласуются с финансовым директором.\n"
            "1.1. Арендная плата 450 000 рублей. Доступ круглосуточно.",
        )
    monkeypatch.setenv("RAG_DECOMPOSE", "1")
    monkeypatch.setenv("RAG_DATE_NOTES", "1")
    monkeypatch.setenv("RAG_RERANK", "0")
    monkeypatch.setenv("RAG_DECOMPOSE_CHECK", "0")
    pipeline = RAGPipeline(Settings(), client)
    pipeline.build(kb)
    pipeline.answer("В мае 2025 года какая арендная плата и пускают ли ночью?")
    sub_user = client.calls[1][1][-1]["content"]
    assert "Дата, на которую задан вопрос: май 2025" in sub_user and "Даты: на май 2025" in sub_user
    assert "«Сейчас», «действующий»" in client.calls[1][1][0]["content"]  # правило о датах у подвопроса
    assert "«Сейчас», «действующий»" in client.calls[-1][1][0]["content"]  # и у сборщика


def test_parts_and_composer_get_no_memory_acts_rule(tmp_path, monkeypatch):
    from legal_rag.prompting import NO_MEMORY_ACTS_RULE

    client = ScriptedClient()
    run(tmp_path, monkeypatch, client, RAG_NO_MEMORY_ACTS=1, RAG_DECOMPOSE_CHECK=0)
    assert NO_MEMORY_ACTS_RULE in client.calls[1][1][0]["content"]  # подвопрос
    assert NO_MEMORY_ACTS_RULE in client.calls[-1][1][0]["content"]  # сборщик
    client = ScriptedClient()
    run(tmp_path, monkeypatch, client, RAG_NO_MEMORY_ACTS=0, RAG_DECOMPOSE_CHECK=0)
    assert NO_MEMORY_ACTS_RULE not in client.calls[-1][1][0]["content"]


def test_planner_search_queries_add_fragments_to_a_simple_question(tmp_path, monkeypatch):
    plan = '{"subquestions": [{"q": "Договор с НДС 20% правильный?"}], "search": ["налоговая ставка 22 процента"]}'
    kb = tmp_path / "kb.zip"
    with zipfile.ZipFile(kb, "w") as archive:
        archive.writestr("документы__Договор.txt", "ДОГОВОР ПОСТАВКИ № П-1\n2.1. Цена включает НДС 20%.")
        archive.writestr("законы__НК_ст164.txt", "Статья 164. Налоговые ставки\n3. Налогообложение производится по налоговой ставке 22 процента.")
        # на базе из двух документов idf у BM25 нулевой — нужны ещё документы
        archive.writestr("документы__Аренда.txt", "ДОГОВОР АРЕНДЫ № А-1\n3.1. Арендная плата 450 000 рублей в месяц.")
        archive.writestr("законы__ТК_ст70.txt", "Статья 70. Испытание\nСрок испытания не может превышать трех месяцев.")
    monkeypatch.setenv("RAG_USE_EMBEDDINGS", "0")
    monkeypatch.setenv("RAG_DECOMPOSE", "1")
    monkeypatch.setenv("RAG_RERANK", "0")
    monkeypatch.setenv("RAG_TOP_K", "1")
    monkeypatch.setenv("RAG_MAX_CHUNKS_PER_DOC", "0")
    for flag, expected in (("1", True), ("0", False)):
        monkeypatch.setenv("RAG_EXTRA_QUERIES", flag)
        client = ScriptedClient(plan=plan)
        pipeline = RAGPipeline(Settings(), client)
        pipeline.build(kb)
        pipeline.answer("В договоре цена включает НДС 20%. Договор правильный?")
        assert ("налоговой ставке 22 процента" in client.calls[-1][1][-1]["content"]) is expected
        assert (pipeline.decompose_stats["search_added"] > 0) is expected



def test_single_answer_with_unknown_reference_is_retried(tmp_path, monkeypatch):
    for single, expected_kinds, stat in (
        ("Плата 450 000 рублей (договор аренды № А-1, п. 1.1).", ["plan", "single"], "answer_cite_ok"),
        ("Плата 450 000 рублей по ст. 614 ГК РФ.", ["plan", "single", "retry"], "answer_cite_unfixed"),
    ):
        client = ScriptedClient(plan=PLAN_ONE, single=single)
        pipeline, answer = run(tmp_path, monkeypatch, client, RAG_ANSWER_CHECK=1)
        assert client.kinds() == expected_kinds and pipeline.decompose_stats[stat] == 1
    retry = client.calls[-1][1]
    assert retry[-2] == {"role": "assistant", "content": "Плата 450 000 рублей по ст. 614 ГК РФ."}
    assert "- ст. 614: нет ни в приведённых документах" in retry[-1]["content"] and "- ГК РФ" in retry[-1]["content"]
    assert answer == "Плата 450 000 рублей по ст. 614 ГК РФ."  # повтор не лучше — остаётся первый ответ


def test_single_answer_retry_is_taken_when_better(tmp_path, monkeypatch):
    class Fixing(ScriptedClient):
        def chat(self, messages, model, temperature, max_tokens, extra=None):
            if messages[-1]["content"].startswith("Проверка нашла в твоём ответе"):
                self.calls.append(("retry", messages, max_tokens, extra))
                return "Плата 450 000 рублей (договор аренды № А-1, п. 1.1)."
            return super().chat(messages, model, temperature, max_tokens, extra)

    client = Fixing(plan=PLAN_ONE, single="Плата 450 000 рублей по ст. 614 ГК РФ.")
    pipeline, answer = run(tmp_path, monkeypatch, client, RAG_ANSWER_CHECK=1)
    assert answer == "Плата 450 000 рублей (договор аренды № А-1, п. 1.1)."
    assert pipeline.decompose_stats["answer_cite_fixed"] == 1
