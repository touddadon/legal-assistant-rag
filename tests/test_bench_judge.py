import json
from datetime import date

import pytest

from bench.cases import Case
from bench.judge import (
    CaseResult,
    JudgeError,
    Round,
    build_reference,
    judge_case,
    ours_score,
    parse_judgement,
    summarize,
)
from legal_rag.kb import KBDocument

CASE = Case(id="x1", type="answer", split="dev", question="Сколько?", golden="Пять (п. 1).", sources=["НК_ст164"])


def judgement(verdict, fab_a=(), fab_b=()):
    return json.dumps({"verdict": verdict, "fabrications_a": list(fab_a), "fabrications_b": list(fab_b), "reason": "r"})


@pytest.mark.parametrize(
    ("verdict", "position", "expected"),
    [("B>>A", "B", 1.0), ("B>A", "B", 0.75), ("A=B", "B", 0.5), ("A>B", "B", 0.25), ("A>>B", "B", 0.0),
     ("A>>B", "A", 1.0), ("A>B", "A", 0.75), ("B>A", "A", 0.25), ("B>>A", "A", 0.0)],
)
def test_ours_score_by_position(verdict, position, expected):
    assert ours_score(verdict, position) == expected


def test_parse_judgement_tolerates_fences_and_spaces():
    text = "```json\n" + judgement("A > B").replace("A>B", "A > B") + "\n```"
    data = parse_judgement(text)
    assert data["verdict"] == "A>B"
    with pytest.raises(JudgeError):
        parse_judgement('{"verdict": "лучше A"}')
    with pytest.raises(JudgeError):
        parse_judgement("без JSON")


def test_two_rounds_with_swapped_positions():
    replies = iter([judgement("B>A"), judgement("A=B")])
    seen = []

    def chat(messages):
        seen.append(messages[1]["content"])
        return next(replies)

    result = judge_case(chat, CASE, answer="НАШ", baseline="БАЗА", docs=[])
    assert "## Ответ A\nБАЗА" in seen[0] and "## Ответ B\nНАШ" in seen[0]
    assert "## Ответ A\nНАШ" in seen[1] and "## Ответ B\nБАЗА" in seen[1]
    assert [r.score for r in result.rounds] == [0.75, 0.5]
    assert result.score == 0.625


def test_judge_is_told_the_date_the_assistant_saw():
    seen = []

    def chat(messages):
        seen.append(messages[1]["content"])
        return judgement("A=B")

    judge_case(chat, CASE, "НАШ", "БАЗА", docs=[], today=date(2026, 11, 12))
    assert all("Сегодня 12.11.2026." in prompt for prompt in seen)


def test_fabrication_in_any_round_zeroes_the_question():
    # раунд 1: наш ответ — B, выдумка у B; раунд 2: наш — A, выдумка только у baseline (B)
    replies = iter([judgement("B>>A", fab_b=["ст. 999"]), judgement("A>B", fab_b=["чужая"])])
    result = judge_case(lambda _: next(replies), CASE, "НАШ", "БАЗА", docs=[])
    assert [r.score for r in result.rounds] == [1.0, 0.75]  # вердикты сохраняем для отчёта
    assert result.rounds[0].fabrications_ours == ["ст. 999"]
    assert result.rounds[1].fabrications_baseline == ["чужая"]
    assert result.fabricated and result.score == 0.0


def test_baseline_fabrication_does_not_zero_ours():
    replies = iter([judgement("B>A", fab_a=["чужая"]), judgement("A>B", fab_b=["чужая"])])
    result = judge_case(lambda _: next(replies), CASE, "НАШ", "БАЗА", docs=[])
    assert not result.fabricated and result.score == 0.75


def test_judge_error_marks_case_after_retries():
    calls = []

    def chat(_):
        calls.append(1)
        return "не JSON"

    result = judge_case(chat, CASE, "НАШ", "БАЗА", docs=[], attempts=2)
    assert len(calls) == 2
    assert result.score is None and "JudgeError" in result.error


def test_reference_shows_sourced_big_law_in_full_and_others_as_outline():
    big = "1. Ставка 0 процентов.\n" + "начало " * 10_000 + "\n3. Налогообложение по ставке 22 процента.\n" + "хвост " * 10_000
    other = "1. Ставка 25 процентов.\n" + "огромная " * 10_000 + "\n1.3. Ставка 0 процентов для сельхозпроизводителей."
    docs = [
        KBDocument(0, "документы компании__Договор.txt", "документы компании / Договор", "Текст договора"),
        KBDocument(1, "законы__НК_ст164_действующая.txt", "законы / НК ст164", big),
        KBDocument(2, "законы__ТК_ст70_действующая.txt", "законы / ТК ст70", "Испытание"),
        KBDocument(3, "законы__НК_ст284_действующая.txt", "законы / НК ст284", other),
    ]
    titles, reference = build_reference(CASE, docs)
    assert titles.count("\n") == 3
    assert "Текст договора" in reference and "Испытание" in reference  # не источник, но ответ может сослаться
    assert big in reference  # источник вопроса — целиком, все пункты
    assert "1. Ставка 25 процентов." in reference and "1.3. Ставка 0 процентов" in reference  # оглавление
    assert "огромная огромная" not in reference


def make_result(score, answer="один два", fabricated=False):
    rnd = Round("B", "A=B", ["x"] if fabricated else [], [], "", score)
    return CaseResult("i", "t", "dev", "own", "q", "g", answer, "b", rounds=[rnd, rnd])


def test_summarize_follows_regulation_formula():
    results = [make_result(1.0), make_result(0.5), make_result(0.75, fabricated=True), make_result(0.75)]
    results.append(CaseResult("e", "t", "dev", "own", "q", "g", "a", "b", error="сбой"))
    summary = summarize(results)
    assert summary["match_rate"] == pytest.approx(2.25 / 4)
    assert summary["win_rate"] == pytest.approx(2 / 3)  # ничья исключена
    assert summary["score"] == pytest.approx(0.7 * 2.25 / 4 + 0.3 * 2 / 3)
    assert (summary["judged"], summary["judge_errors"], summary["fabricated"]) == (4, 1, 1)


def test_summarize_all_ties_gives_neutral_win_rate():
    assert summarize([make_result(0.5)])["win_rate"] == 0.5


def test_case_result_roundtrip():
    result = make_result(0.75)
    assert CaseResult.from_dict(json.loads(json.dumps(result.to_dict()))).score == 0.75
