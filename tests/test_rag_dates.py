from datetime import date

import pytest

from legal_rag.dates import question_period

TODAY = date(2026, 11, 13)


@pytest.mark.parametrize(
    "question, label",
    [
        ("Сотрудник в мае 2025 года работал сверхурочно. Как оплачивалось?", "май 2025 (01.05.2025–31.05.2025)"),
        ("В январе 2025 года заключили договор на 2 млн рублей.", "январь 2025 (01.01.2025–31.01.2025)"),
        ("Договор на 12 млн рублей заключали в августе 2024 года.", "август 2024 (01.08.2024–31.08.2024)"),
        ("Какая ставка была в 2024 году?", "2024 год (01.01.2024–31.12.2024)"),
        ("Какая ставка налога на прибыль в 2025 г.?", "2025 год (01.01.2025–31.12.2025)"),
        ("Что было с 01.03.2025?", "01.03.2025"),
        ("Что нужно было сделать 15 апреля 2025 года?", "15.04.2025"),
        ("Какой МРОТ действует сейчас?", "13.11.2026"),
        ("Согласно регламенту ред. от 01.03.2025, что нужно 15 апреля 2025 года?", "15.04.2025"),
        # «ещё действует» — вопрос на сегодня, «до конца 2024 года» — срок договора, а не дата вопроса
        ("Договор с «Альфа-Трейдинг» ещё действует? Он же был до конца 2024 года.", "13.11.2026"),
        # дата — предмет вопроса, а не дата, на которую он задан
        ("Изменения в статью 59 ТК РФ с 1 марта 2027 года уже действуют?", "13.11.2026"),
        ("Вступили ли в силу изменения с 01.09.2026?", "13.11.2026"),
        # несколько дат — весь промежуток
        (
            "Договор подписали в январе 2025 года. Давай перепишем дату на март 2025.",
            "январь 2025 — март 2025 (01.01.2025–31.03.2025)",
        ),
    ],
)
def test_question_period(question, label):
    assert question_period(question, TODAY).label == label


@pytest.mark.parametrize(
    "question",
    [
        "Какая арендная плата?",
        "По договору от 12 февраля 2024 г. какой срок поставки?",  # дата документа, а не вопроса
        "Договор от 20.06.2023 — какая неустойка?",
    ],
)
def test_no_period(question):
    assert question_period(question, TODAY) is None


def test_dialogue_uses_user_turns_not_assistant_ones():
    question = (
        "Пользователь: В марте 2025 подписали договор.\n"
        "Ассистент: По регламенту, действующему с 01.09.2026, …\n"
        "Пользователь: А согласовывать его нужно было?"
    )
    assert question_period(question, TODAY).label == "март 2025 (01.03.2025–31.03.2025)"
    last_has_date = "Пользователь: В марте 2025 подписали.\nАссистент: Да.\nПользователь: А в 2024 году?"
    assert question_period(last_has_date, TODAY).text == "2024 год"  # последняя реплика важнее


from legal_rag.dates import Period, document_note  # noqa: E402
from legal_rag.metadata import CORPORATE, LAW, DocMeta  # noqa: E402

JAN_2025 = Period(date(2025, 1, 1), date(2025, 1, 31), "январь 2025")
MAY_2025 = Period(date(2025, 5, 1), date(2025, 5, 31), "май 2025")


def test_company_document_notes():
    old = DocMeta(CORPORATE, valid_from="10.01.2023", valid_to="01.03.2025", lost_force=True)
    new = DocMeta(CORPORATE, valid_from="01.03.2025")
    assert "действовал" in document_note(old, JAN_2025, TODAY) and "не" not in document_note(old, JAN_2025, TODAY)
    assert document_note(old, MAY_2025, TODAY).endswith("уже не действовал: утратил силу с 01.03.2025")
    assert document_note(new, JAN_2025, TODAY).endswith("ещё не действовал: действует с 01.03.2025")
    march = Period(date(2025, 3, 1), date(2025, 3, 31), "март 2025")
    assert "вступил в силу в течение периода" in document_note(new, Period(date(2025, 2, 1), date(2025, 3, 31), "февраль–март"), TODAY)
    assert document_note(old, march, TODAY).endswith("уже не действовал: утратил силу с 01.03.2025")
    renew = DocMeta(CORPORATE, valid_from="20.06.2023", valid_to="31.12.2024", auto_renew=True)
    assert "продлевается автоматически" in document_note(renew, MAY_2025, TODAY)
    expired = DocMeta(CORPORATE, valid_from="20.06.2023", valid_to="31.12.2024")
    assert "срок действия уже истёк" in document_note(expired, MAY_2025, TODAY)
    assert document_note(new, None, TODAY) == ""  # без даты в вопросе документам компании пометки не нужны


def test_law_notes_whole_article_points_and_future():
    whole = DocMeta(LAW, changes=["01.09.2026"], article_changes=["01.09.2026"], as_of="10.10.2026")
    assert "редакции, действовавшей на май 2025, в базе нет" in document_note(whole, MAY_2025, TODAY)
    points = DocMeta(LAW, changes=["01.01.2026"], as_of="10.10.2026")
    note = document_note(points, MAY_2025, TODAY)
    assert "менялись отдельные пункты (01.01.2026)" in note and "в базе нет" in note
    future = DocMeta(LAW, changes=["01.09.2026", "01.03.2027"], article_changes=["01.03.2027"])
    assert document_note(future, None, TODAY).startswith("изменения с 01.03.2027 ещё не вступили в силу")
    unchanged = DocMeta(LAW, changes=["01.01.2007"])
    assert document_note(unchanged, MAY_2025, TODAY) == "" and document_note(unchanged, None, TODAY) == ""


def test_date_rule_and_period_only_with_flag():
    from legal_rag.prompting import SYSTEM_PROMPT, build_messages

    plain = build_messages("q", "ctx", today=TODAY)
    assert plain[0]["content"] == SYSTEM_PROMPT and "Дата, на которую" not in plain[1]["content"]
    dated = build_messages("q", "ctx", today=TODAY, date_rule=True, period_label="май 2025")
    assert "Сегодня 13.11.2026. «Сейчас»" in dated[0]["content"]
    assert "Дата, на которую задан вопрос: май 2025." in dated[1]["content"]


def test_pipeline_puts_notes_under_document_headers(tmp_path, monkeypatch):
    import zipfile

    from legal_rag.config import Settings
    from legal_rag.pipeline import RAGPipeline

    class Client:
        messages = None

        def embed(self, texts, model):
            from legal_rag.llm import LLMError

            raise LLMError("нет")

        def chat(self, messages, model, temperature, max_tokens, extra=None):
            self.messages = messages
            return "ok"

    kb = tmp_path / "kb.zip"
    with zipfile.ZipFile(kb, "w") as archive:
        archive.writestr(
            "документы__Регламент ред 2023.txt",
            "РЕДАКЦИЯ УТРАТИЛА СИЛУ с 01.03.2025\nРЕГЛАМЕНТ СОГЛАСОВАНИЯ ДОГОВОРОВ\nРедакция от 10.01.2023\n"
            "2.3. Договоры свыше 1 000 000 рублей согласуются с финансовым директором.",
        )
    for flag, expected in (("1", True), ("0", False)):
        monkeypatch.setenv("RAG_DATE_NOTES", flag)
        monkeypatch.setenv("RAG_RERANK", "0")
        client = Client()
        pipeline = RAGPipeline(Settings(), client)
        pipeline.build(kb)
        pipeline.answer("В мае 2025 года нужно ли согласовывать договор на 2 млн рублей с финансовым директором?")
        user = client.messages[1]["content"]
        assert ("Даты: на май 2025 (01.05.2025–31.05.2025) уже не действовал" in user) is expected
        assert ("Дата, на которую задан вопрос: май 2025" in user) is expected
