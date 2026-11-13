from legal_rag.kb import KBDocument
from legal_rag.metadata import CORPORATE, LAW, DocMeta, normalize_date, parse_metadata, related_documents, sentence_case

CONTRACT = """ДОГОВОР ПОСТАВКИ № П-17/2024
г. Москва — 12 февраля 2024 г.
ООО «Альфа-Трейд» (ИНН 7701234567), именуемое в дальнейшем «Поставщик», с одной стороны, и
ООО «Меридиан» (ИНН 7709876543), именуемое в дальнейшем «Покупатель», с другой стороны,
1. Предмет договора"""

ADDENDUM = """ДОПОЛНИТЕЛЬНОЕ СОГЛАШЕНИЕ № 1
к договору поставки № П-17/2024 от 12 февраля 2024 г.
г. Москва — 3 сентября 2024 г.
ООО «Альфа-Трейд» («Поставщик») и ООО «Меридиан» («Покупатель») заключили соглашение."""

OLD_REG = """РЕДАКЦИЯ УТРАТИЛА СИЛУ с 01.03.2025 в связи с утверждением новой редакции регламента (приказ № 14-П от 17.02.2025).
РЕГЛАМЕНТ СОГЛАСОВАНИЯ ДОГОВОРОВ ООО «МЕРИДИАН»
Утверждён приказом генерального директора № 2-П от 10.01.2023
Редакция от 10.01.2023
1. Общие положения"""

NEW_REG = """РЕГЛАМЕНТ СОГЛАСОВАНИЯ ДОГОВОРОВ ООО «МЕРИДИАН»
Утверждён приказом генерального директора № 14-П от 17.02.2025
Редакция от 01.03.2025. Действует с 01.03.2025. Редакция от 10.01.2023 утрачивает силу.
1. Общие положения"""

LETTER = """ООО «МЕРИДИАН»
Служба комплаенс
Исх. № К-12 от 15.04.2025
Руководителям структурных подразделений
О санкционной проверке иностранных контрагентов
Уважаемые коллеги!"""

LAW_TEXT = """Источник: Статья 164. НК РФ Налоговые ставки. Налоговый кодекс Российской Федерации (НК РФ)
URL: https://base.garant.ru/10900200/x/
Дата выгрузки: 10.10.2026

Статья 164. Налоговые ставки"""

FZ_TEXT = """Источник: Статья 1. Федеральный закон от 19.06.2000 N 82-ФЗ "О минимальном размере оплаты труда" (с изменениями)
URL: https://base.garant.ru/12119913/x/
Дата выгрузки: 10.10.2026"""


def test_contract_number_date_parties():
    m = parse_metadata("kb/документы компании__Договор поставки П-17-2024 Альфа-Трейд.txt", CONTRACT)
    assert m.category == CORPORATE and m.group == "документы компании"
    assert (m.kind, m.number, m.date) == ("Договор поставки", "П-17/2024", "12.02.2024")
    assert m.parties == ["ООО «Альфа-Трейд»", "ООО «Меридиан»"]
    assert m.label == "Договор поставки № П-17/2024 от 12.02.2024; стороны: ООО «Альфа-Трейд», ООО «Меридиан»"


def test_addendum_date_is_its_own_not_parent():
    m = parse_metadata("документы компании__Доп соглашение 1.txt", ADDENDUM)
    assert (m.kind, m.number, m.date) == ("Дополнительное соглашение", "1", "03.09.2024")
    assert m.parent == "договору поставки № П-17/2024"


def test_regulation_versions_get_status():
    old = parse_metadata("документы компании__Регламент ред 2023 (утратил силу).txt", OLD_REG)
    new = parse_metadata("документы компании__Регламент ред 2025.txt", NEW_REG)
    assert old.lost_force and old.status == "УТРАТИЛ СИЛУ с 01.03.2025"
    assert old.number == "" and old.date == "10.01.2023"  # № приказа — не номер регламента
    # «Редакция от 10.01.2023 утрачивает силу» в новой редакции говорит о старой, а не о ней самой
    assert not new.lost_force and new.status == "действует с 01.03.2025" and new.date == "01.03.2025"
    assert new.kind == old.kind == "Регламент согласования договоров ООО «МЕРИДИАН», ред."


def test_letter_author_and_subject():
    m = parse_metadata("документы компании__Письмо.txt", LETTER)
    assert (m.kind, m.number, m.date) == ("Письмо", "К-12", "15.04.2025")
    assert m.author == "Служба комплаенс"
    assert m.subject == "О санкционной проверке иностранных контрагентов"
    assert m.parties == []


def test_law_article_code_title_status():
    m = parse_metadata("законы__НК_ст164_действующая.txt", LAW_TEXT)
    assert m.category == LAW
    assert (m.law_code, m.article, m.article_title, m.as_of) == ("НК РФ", "164", "Налоговые ставки", "10.10.2026")
    assert m.label == "НК РФ, ст. 164 «Налоговые ставки»; действующая редакция (по состоянию на 10.10.2026)"


def test_federal_law_title_from_quotes():
    m = parse_metadata("законы__МРОТ_ст1_действующая.txt", FZ_TEXT)
    assert (m.law_code, m.article, m.article_title) == ("82-ФЗ", "1", "О минимальном размере оплаты труда")


def test_unknown_document_degrades_gracefully():
    m = parse_metadata("что-то.txt", "Просто текст без шапки.\nВторая строка.")
    assert m.category == CORPORATE and m.kind == "что-то" and m.label == "что-то"
    assert parse_metadata("пусто.txt", "").label == "пусто"


def test_law_detected_by_content_without_group():
    assert parse_metadata("b.txt", "Статья 70. Испытание\nСрок испытания").category == LAW


def test_kb_document_fills_meta():
    doc = KBDocument(0, "документы компании__Договор.txt", "документы компании / Договор", CONTRACT)
    assert doc.meta.number == "П-17/2024"


def test_helpers():
    assert normalize_date("г. Химки — 1 августа 2024 г.") == "01.08.2024"
    assert normalize_date("от 3.9.2024") == "03.09.2024"
    assert sentence_case("СЛУЖЕБНАЯ ЗАПИСКА ООО «МЕРИДИАН»") == "Служебная записка ООО «МЕРИДИАН»"


def test_related_documents_link_addenda_and_editions_only():
    metas = {
        0: DocMeta(CORPORATE, kind="Договор поставки", number="П-17/2024"),
        1: DocMeta(CORPORATE, kind="Дополнительное соглашение", number="1", parent="договору поставки № П-17/2024"),
        2: DocMeta(CORPORATE, kind="Договор поставки", number="ПТ-05/2023"),
        3: DocMeta(CORPORATE, kind="Регламент согласования, ред.", lost_force=True),
        4: DocMeta(CORPORATE, kind="Регламент согласования, ред."),
        5: DocMeta(LAW, kind="Статья закона"),
        6: DocMeta(LAW, kind="Статья закона"),
    }
    assert related_documents(metas) == {0: [1], 1: [0], 3: [4], 4: [3]}


def test_validity_of_company_documents():
    from legal_rag.metadata import parse_metadata

    contract = parse_metadata(
        "документы__Договор поставки ПТ-05-2023.txt",
        "ДОГОВОР ПОСТАВКИ № ПТ-05/2023\nг. Москва — 20 июня 2023 г.\n9.1. Договор действует до 31 декабря 2024 г. "
        "и автоматически продлевается на каждый следующий календарный год.",
    )
    assert (contract.valid_from, contract.valid_to, contract.auto_renew) == ("20.06.2023", "31.12.2024", True)
    old = parse_metadata(
        "документы__Регламент ред 2023.txt",
        "РЕДАКЦИЯ УТРАТИЛА СИЛУ с 01.03.2025\nРЕГЛАМЕНТ СОГЛАСОВАНИЯ ДОГОВОРОВ ООО «МЕРИДИАН»\nРедакция от 10.01.2023",
    )
    assert (old.valid_from, old.valid_to) == ("10.01.2023", "01.03.2025")
    new = parse_metadata(
        "документы__Регламент ред 2025.txt",
        "РЕГЛАМЕНТ СОГЛАСОВАНИЯ ДОГОВОРОВ ООО «МЕРИДИАН»\nРедакция от 01.03.2025\nДействует с 01.03.2025.",
    )
    assert (new.valid_from, new.valid_to) == ("01.03.2025", "")


def test_law_change_dates_sorted_and_unique():
    from legal_rag.metadata import parse_metadata, to_date

    law = parse_metadata(
        "законы__ТК_ст59_действующая.txt",
        "Источник: Статья 59. ТК РФ Срочный трудовой договор.\nДата выгрузки: 10.10.2026\n\n"
        "Статья 59 изменена с 1 марта 2027 г. - Федеральный закон\n\nСтатья 59 изменена с 1 сентября 2026 г. - ФЗ\n"
        "Статья 59. Срочный трудовой договор\nПункт 3 изменен с 1 сентября 2026 г.\n",
    )
    assert law.changes == ["01.09.2026", "01.03.2027"]
    assert to_date("1 марта 2027 г.").isoformat() == "2027-03-01" and to_date("нет даты") is None
