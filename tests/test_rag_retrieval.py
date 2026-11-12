import numpy as np

from legal_rag.chunking import chunk_documents
from legal_rag.kb import KBDocument
from legal_rag.retrieval import HybridRetriever, tokenize

DOCS = [
    KBDocument(0, "a.txt", "документы / Договор аренды Северный Склад", "1. Арендная плата\n1.1. Арендная плата составляет 450 000 рублей в месяц."),
    KBDocument(1, "b.txt", "документы / Договор поставки Альфа-Трейд", "1. Гарантия\n1.1. Гарантийный срок составляет 24 месяца."),
    KBDocument(2, "c.txt", "законы / ТК ст70", "Статья 70. Испытание\nСрок испытания не может превышать трех месяцев."),
]


def keyword_embedder(texts):
    """Детерминированный фейковый эмбеддер: «семантика» = наличие ключевых тем."""
    topics = ["аренд", "гарант", "испыт"]
    return np.array([[float(t in text.lower()) + 0.01 for t in topics] for text in texts], dtype="float32")


def test_tokenize_stems_and_drops_stopwords():
    assert tokenize("Арендная плата по договору") == ["арендн", "плата", "догово"]
    assert tokenize("П-17/2024") == ["п", "17", "2024"]


def test_bm25_only_finds_relevant_chunk():
    retriever = HybridRetriever(chunk_documents(DOCS), DOCS)
    assert not retriever.dense_enabled
    hits = retriever.search("Какая арендная плата?", top_k=2)
    assert hits[0].chunk.doc_id == 0 and hits[0].dense_rank is None


def test_dense_helps_when_no_word_overlap():
    retriever = HybridRetriever(chunk_documents(DOCS), DOCS, embed=keyword_embedder)
    hits = retriever.search("испытательный период новичка", top_k=1)
    assert hits[0].chunk.doc_id == 2


def test_broken_embedder_falls_back_to_bm25():
    def broken(texts):
        raise RuntimeError("proxy down")

    retriever = HybridRetriever(chunk_documents(DOCS), DOCS, embed=broken)
    assert not retriever.dense_enabled
    assert retriever.search("гарантийный срок", top_k=1)[0].chunk.doc_id == 1


def test_multi_query_promotes_chunk_found_by_several_formulations():
    retriever = HybridRetriever(chunk_documents(DOCS), DOCS)
    single = retriever.search("срок", top_k=3)
    assert single[0].chunk.doc_id in (1, 2)  # «срок» есть и в гарантии, и в испытании
    hits = retriever.search_many(["срок", "испытание работника", "срок испытания не может превышать"], top_k=3)
    assert hits[0].chunk.doc_id == 2 and hits[0].bm25_rank == 0
    assert retriever.search_many(["Какая арендная плата?"], 2)[0].chunk.chunk_id == retriever.search("Какая арендная плата?", 2)[0].chunk.chunk_id


def test_allowed_filter_frees_slots_instead_of_shrinking_result():
    retriever = HybridRetriever(chunk_documents(DOCS), DOCS, pool=1)
    law = {i for i, c in enumerate(retriever.chunks) if c.doc_id == 2}
    query = "гарантийный срок составляет 24 месяца, срок испытания"
    assert retriever.search(query, top_k=5)[0].chunk.doc_id == 1  # в пул из одного места попадает договор
    hits = retriever.search_many([query], top_k=5, allowed=law)
    assert [h.chunk.doc_id for h in hits] == [2]  # фильтр применён до усечения пула


def test_multi_query_embeds_all_queries_in_one_call():
    calls = []

    def embedder(texts):
        calls.append(len(texts))
        return keyword_embedder(texts)

    retriever = HybridRetriever(chunk_documents(DOCS), DOCS, embed=embedder)
    calls.clear()
    hits = retriever.search_many(["испытательный период новичка", "проверка нового сотрудника испытание"], top_k=1)
    assert calls == [2] and hits[0].chunk.doc_id == 2 and hits[0].dense_rank == 0
