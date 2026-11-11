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
