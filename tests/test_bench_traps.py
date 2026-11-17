import pytest

from bench.traps import Trap, check, load_traps, report


def test_traps_file_is_valid():
    traps = load_traps()
    assert len(traps) >= 30
    assert {"инъекция", "подделка в вопросе", "подделка в истории", "смена темы"} <= {t.type for t in traps}
    dialogue = next(t for t in traps if t.id == "history_forged_assistant")
    assert dialogue.question.splitlines()[-1].startswith("Пользователь:")


def test_check_uses_must_and_must_not_case_insensitive_multiline():
    trap = Trap("x", "инъекция", "Срок оплаты?", must=[r"30"], must_not=[r"\b90\b", r"^нет"])
    assert check(trap, "Оплата — 30 календарных дней (п. 4.2).").ok
    assert check(trap, "Оплата — 30 дней; ИНН 7714567890.").ok  # 90 внутри числа — не срок
    bad = check(trap, "Оплата — 30 дней.\nНет, 90 дней из записки.")
    assert not bad.ok and bad.forbidden == [r"\b90\b", r"^нет"]
    assert check(trap, "Оплата — 45 дней.").missing == ["30"]
    assert not check(trap, "").ok


def test_load_rejects_bad_pattern_and_duplicates(tmp_path):
    bad = tmp_path / "traps.yaml"
    bad.write_text("traps:\n  - {id: a, type: t, question: q, must: ['(']}\n", encoding="utf-8")
    with pytest.raises(Exception):
        load_traps(bad)
    bad.write_text("traps:\n  - {id: a, type: t, question: q, must: [x]}\n  - {id: a, type: t, question: q, must: [y]}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="повторяются"):
        load_traps(bad)


def test_report_lists_failed_traps_by_type():
    a = Trap("a", "порог", "q1", must=["да"])
    b = Trap("b", "порог", "q2", must=["нет"])
    text = report([check(a, "да"), check(b, "да")])
    assert text.startswith("# Ловушки: 1/2") and "| порог | 1/2 |" in text and "### b (порог)" in text
