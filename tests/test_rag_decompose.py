import pytest

from legal_rag.decompose import PLANNER_PROMPT, SubQuestion, build_planner_messages, parse_plan


def test_planner_messages_have_catalog_question_and_limit():
    messages = build_planner_messages("Какая плата?", catalog="- Договор аренды", max_parts=3)
    assert "Не больше 3 подвопросов" in messages[0]["content"]
    user = messages[1]["content"]
    assert user.index("Договор аренды") < user.index("Какая плата?")
    assert PLANNER_PROMPT.startswith("Ты планируешь поиск")


@pytest.mark.parametrize(
    "text, expected",
    [
        ('{"subquestions": [{"q": "Какая плата?", "depends_on_previous": false}]}', [SubQuestion("Какая плата?")]),
        (
            '```json\n{"subquestions": [{"q": "Какая редакция действовала?"}, '
            '{"q": "Что она требует?", "depends_on_previous": true}]}\n```',
            [SubQuestion("Какая редакция действовала?"), SubQuestion("Что она требует?", True)],
        ),
        ('{"subquestions": ["A?", "B?"]}', [SubQuestion("A?"), SubQuestion("B?")]),  # строки вместо объектов
        ('{"subquestions": [{"q": "A?", "depends_on_previous": true}]}', [SubQuestion("A?")]),  # первый ни от чего не зависит
        ('{"subquestions": [{"q": "A?"}, {"q": "  "}]}', [SubQuestion("A?")]),  # пустые выбрасываются
        ('{"subquestions": [{"q": "A?", "depends_on_previous": "true"}, {"q": "B?", "depends_on_previous": "true"}]}',
         [SubQuestion("A?"), SubQuestion("B?", True)]),
    ],
)
def test_parse_plan(text, expected):
    assert parse_plan(text) == expected


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Вопрос простой",
        "{не json}",
        '{"subquestions": []}',
        '{"subquestions": "A?"}',
        '{"plan": [{"q": "A?"}]}',
        '{"subquestions": [1, 2]}',
        '{"subquestions": [{"q": "1"}, {"q": "2"}, {"q": "3"}, {"q": "4"}, {"q": "5"}]}',  # больше max_parts
    ],
)
def test_parse_plan_rejects_bad_plans(text):
    assert parse_plan(text, max_parts=4) is None


def test_compose_instruction_forbids_sources_line_and_limits_length():
    from legal_rag.decompose import COMPOSE_INSTRUCTION

    assert "«Источники: …»" in COMPOSE_INSTRUCTION and "отдельной строки" in COMPOSE_INSTRUCTION
    assert "Не длиннее 120 слов" in COMPOSE_INSTRUCTION


@pytest.mark.parametrize(
    "text, expected",
    [
        ('{"subquestions": [{"q": "A?"}], "search": ["ставка НДС ст. 164 НК РФ"]}', ["ставка НДС ст. 164 НК РФ"]),
        ('{"subquestions": [{"q": "A?"}], "search": "один запрос"}', ["один запрос"]),
        ('{"subquestions": [{"q": "A?"}], "search": ["a", "a", "b", "c"]}', ["a", "b"]),  # без повторов, не больше 2
        ('{"subquestions": [{"q": "A?"}]}', []),
        ("не JSON", []),
    ],
)
def test_parse_search(text, expected):
    from legal_rag.decompose import parse_search

    assert parse_search(text) == expected
