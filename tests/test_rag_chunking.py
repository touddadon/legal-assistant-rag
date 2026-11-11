import zipfile

from legal_rag.chunking import chunk_document, chunk_search_text, is_heading, split_long
from legal_rag.kb import KBDocument, display_name, load_documents

CONTRACT = """ДОГОВОР АРЕНДЫ № А-1/2024
г. Москва — 1 августа 2024 г.
1. Предмет договора
1.1. Арендодатель передаёт помещение.
1.2. Помещение используется для хранения.
3. Арендная плата
3.1. Арендная плата составляет 450 000 рублей в месяц.
3.2. Плата вносится не позднее 5-го числа.
"""

LAW = """Источник: Статья 70. ТК РФ
Статья 70 изменена с 1 сентября 2026 г. - Федеральный закон
Статья 70. Испытание при приеме на работу
При заключении трудового договора может быть предусмотрено испытание.
Срок испытания не может превышать трех месяцев.
"""


def doc(text: str) -> KBDocument:
    return KBDocument(0, "a.txt", "a", text)


def test_display_name():
    assert display_name("законы__ТК_ст70_действующая.txt") == "законы / ТК ст70 действующая"


def test_headings():
    assert is_heading("3. Арендная плата")
    assert is_heading("Статья 70. Испытание при приеме на работу")
    assert not is_heading("3.1. Арендная плата составляет 450 000 рублей.")
    assert not is_heading("Статья 70 изменена с 1 сентября 2026 г. - Федеральный закон")
    assert not is_heading("1 августа 2024")


def test_contract_split_by_sections():
    chunks = chunk_document(doc(CONTRACT))
    sections = [c.section for c in chunks]
    assert sections == [None, "1. Предмет договора", "3. Арендная плата"]
    rent = chunks[2]
    assert rent.clauses == ["3.1", "3.2"]
    assert rent.text.startswith("3. Арендная плата\n3.1.")


def test_law_article_is_section_and_note_is_not():
    chunks = chunk_document(doc(LAW))
    article = [c for c in chunks if c.section == "Статья 70. Испытание при приеме на работу"]
    assert len(article) == 1 and "ст. 70" in article[0].clauses
    assert "трех месяцев" in article[0].text


def test_small_clauses_are_merged_and_big_ones_split():
    text = "\n".join(f"{i}. " + "слово " * 30 for i in range(1, 30))
    chunks = chunk_document(doc(text), target_chars=600, max_chars=1000)
    assert 1 < len(chunks) < 29
    assert all(len(c.text) <= 1000 for c in chunks)
    assert [c.ordinal for c in chunks] == list(range(len(chunks)))


def test_split_long_respects_limit():
    parts = split_long("Первое предложение. " * 200, 300)
    assert all(len(p) <= 300 for p in parts)


def test_search_text_has_document_and_section():
    d = KBDocument(0, "документы__Договор.txt", "документы / Договор", CONTRACT)
    chunk = chunk_document(d)[2]
    assert chunk_search_text(chunk, d).startswith("документы / Договор\n3. Арендная плата")


def test_load_documents_from_zip(tmp_path):
    path = tmp_path / "kb.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("законы__ТК.txt", LAW)
        archive.writestr("__MACOSX/._x.txt", "мусор")
        archive.writestr("image.png", b"\x89PNG")
    docs = load_documents(path)
    assert [d.title for d in docs] == ["законы / ТК"]
