import zipfile

from legal_rag.chunking import chunk_documents
from legal_rag.config import Settings
from legal_rag.kb import KBDocument
from legal_rag.pipeline import RAGPipeline, clean_answer
from legal_rag.prompting import FALLBACK_ANSWER, build_context
from legal_rag.retrieval import HybridRetriever
from legal_rag.llm import LLMError

SMALL = KBDocument(0, "a.txt", "документы / Договор аренды", "ДОГОВОР АРЕНДЫ № А-1\n1. Плата\n1.1. Арендная плата 450 000 рублей.\n2. Доступ\n2.1. Доступ круглосуточно.")
BIG_TEXT = "Источник: НК РФ ст. 284\n" + "\n".join(f"{i}. " + ("налог прибыль ставка " * 40) for i in range(1, 40)) + "\n40. Ставка по прибыли составляет 25 процентов."
BIG = KBDocument(1, "b.txt", "законы / НК ст284", BIG_TEXT)
DOCS = [SMALL, BIG]


class FakeClient:
    def __init__(self, answer="**Ответ:** 450 000 рублей (п. 1.1).", fail_chat=False):
        self.answer = answer
        self.fail_chat = fail_chat
        self.messages = None

    def embed(self, texts, model):
        raise LLMError("нет эмбеддера")

    def rerank(self, query, documents, model, top_n):
        return list(reversed([(i, 1.0) for i in range(len(documents))]))[:top_n]

    def chat(self, messages, model, temperature, max_tokens):
        if self.fail_chat:
            raise LLMError("down")
        self.messages = messages
        return self.answer


def retriever():
    return HybridRetriever(chunk_documents(DOCS), DOCS)


def test_docs_mode_gives_small_doc_whole_and_big_doc_in_fragments():
    r = retriever()
    hits = r.search("арендная плата ставка прибыли 25 процентов", 8)
    context = build_context(hits, r.docs, mode="docs", full_doc_max_chars=2000)
    assert SMALL.text in context  # маленький документ целиком
    assert "25 процентов" in context and BIG.text not in context  # большой — фрагментами
    assert "Источник: НК РФ ст. 284" in context  # шапка большого документа


def test_chunks_mode_never_includes_whole_small_doc():
    r = retriever()
    hits = r.search("арендная плата", 1)
    context = build_context(hits, r.docs, mode="chunks")
    assert "1.1. Арендная плата" in context and "Доступ круглосуточно" not in context


def test_context_respects_budget():
    r = retriever()
    hits = r.search("налог прибыль ставка", 20)
    assert len(build_context(hits, r.docs, mode="chunks", max_chars=3000)) <= 3100


def test_clean_answer_single_line_without_markdown():
    assert clean_answer("**Да.**\n- пункт 1\n# Итог") == "Да. пункт 1 Итог"
    assert len(clean_answer("слово " * 5000)) <= 10_000
    assert clean_answer("   ") == FALLBACK_ANSWER


def make_kb(tmp_path):
    path = tmp_path / "kb.zip"
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr("документы__Договор аренды.txt", SMALL.text)
    return path


def test_pipeline_end_to_end_without_embeddings(tmp_path, monkeypatch):
    monkeypatch.setenv("RAG_RERANK", "1")
    client = FakeClient()
    pipeline = RAGPipeline(Settings(), client)
    pipeline.build(make_kb(tmp_path))
    assert pipeline.answer("Какая арендная плата?") == "Ответ: 450 000 рублей (п. 1.1)."
    user_message = client.messages[1]["content"]
    assert "Арендная плата 450 000" in user_message and "Какая арендная плата?" in user_message


def test_pipeline_returns_fallback_when_nothing_found(tmp_path):
    pipeline = RAGPipeline(Settings(), FakeClient())
    pipeline.build(make_kb(tmp_path))
    assert pipeline.answer("пособие беременности") == FALLBACK_ANSWER
