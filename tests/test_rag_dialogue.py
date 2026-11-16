import zipfile

from legal_rag.config import Settings
from legal_rag.dialogue import FULL_WEIGHT, LAST_WEIGHT, WINDOW_MAX_CHARS, WINDOW_WEIGHT, dialogue_query, split_turns
from legal_rag.kb import load_documents
from legal_rag.chunking import chunk_documents
from legal_rag.pipeline import RAGPipeline
from legal_rag.retrieval import HybridRetriever

DIALOGUE = (
    "Пользователь: Какая арендная плата по договору с «Северным Складом»?\n"
    "Ассистент: 450 000 рублей в месяц (п. 3.1).\n"
    "Пользователь: Понял. Другой вопрос: какой срок испытания у главного бухгалтера?\n"
    "Ассистент: Не более шести месяцев (ТК РФ, ст. 70).\n"
    "Пользователь: А у второго поставщика, у «Альфа-Трейдинг»?"
)


def test_plain_question_has_no_dialogue_query():
    assert dialogue_query("Какая арендная плата?") is None
    assert dialogue_query("Пользователь: Какая арендная плата?") is None  # одна реплика — не диалог
    assert dialogue_query("Пользователь: Вопрос?\nАссистент: Ответ.") is None  # последней репликой не пользователь


def test_dialogue_query_weights_last_turn_window_and_whole_dialogue():
    assert [role for role, _ in split_turns(DIALOGUE)] == ["Пользователь", "Ассистент"] * 2 + ["Пользователь"]
    dq = dialogue_query(DIALOGUE)
    (last, w1), (window, w2), (full, w3) = dq.weighted
    assert last == "А у второго поставщика, у «Альфа-Трейдинг»?" and w1 == LAST_WEIGHT
    assert window.startswith("Пользователь: Понял.") and window.endswith(last) and "450 000" not in window
    assert w2 == WINDOW_WEIGHT and full == DIALOGUE and w3 == FULL_WEIGHT
    assert dq.rerank == window and LAST_WEIGHT > WINDOW_WEIGHT > FULL_WEIGHT


def test_long_window_keeps_last_turn():
    question = "Пользователь: Вопрос?\nАссистент: " + "длинный ответ " * 400 + "\nПользователь: А срок?"
    dq = dialogue_query(question)
    assert len(dq.rerank) == WINDOW_MAX_CHARS and dq.rerank.endswith("Пользователь: А срок?")


def make_retriever(tmp_path):
    kb = tmp_path / "kb.zip"
    with zipfile.ZipFile(kb, "w") as archive:
        archive.writestr("документы__Аренда.txt", "ДОГОВОР АРЕНДЫ № А-1\n3.1. Арендная плата 450 000 рублей в месяц.")
        archive.writestr("документы__Поставка.txt", "ДОГОВОР ПОСТАВКИ № ПТ-5\n5.2. Неустойка за просрочку оплаты 0,05% в день.")
        archive.writestr("законы__ТК_ст70.txt", "Статья 70. Испытание\nСрок испытания главного бухгалтера не более шести месяцев.")
        archive.writestr("законы__НК.txt", "Статья 164. Налоговые ставки\nСтавка 22 процента.")
    docs = load_documents(kb)
    return HybridRetriever(chunk_documents(docs), docs), kb


def test_search_weighted_matches_search_for_one_query_and_respects_weights(tmp_path):
    retriever, _ = make_retriever(tmp_path)
    single = retriever.search("арендная плата", 4)
    weighted = retriever.search_weighted([("арендная плата", 1.0)], 4)
    assert [(h.chunk.chunk_id, h.score, h.bm25_rank) for h in single] == [(h.chunk.chunk_id, h.score, h.bm25_rank) for h in weighted]
    top = lambda queries: retriever.docs[retriever.search_weighted(queries, 1)[0].chunk.doc_id].name  # noqa: E731
    assert "Аренда" in top([("арендная плата", 2.0), ("неустойка просрочка оплаты", 1.0)])
    assert "Поставка" in top([("арендная плата", 1.0), ("неустойка просрочка оплаты", 2.0)])


class RecordingClient:
    def __init__(self):
        self.rerank_queries = []

    def rerank(self, query, documents, model, top_n, timeout=None, max_retries=None):
        self.rerank_queries.append(query)
        return [(i, 1.0) for i in range(len(documents))][:top_n]

    def chat(self, messages, model, temperature, max_tokens, **kwargs):
        return "0,05% в день (п. 5.2)."


def test_pipeline_reranks_dialogue_by_window_only_with_flag(tmp_path, monkeypatch):
    _, kb = make_retriever(tmp_path)
    monkeypatch.setenv("RAG_USE_EMBEDDINGS", "0")
    monkeypatch.setenv("RAG_RERANK", "1")
    for flag in ("1", "0"):
        monkeypatch.setenv("RAG_DIALOGUE_QUERY", flag)
        client = RecordingClient()
        pipeline = RAGPipeline(Settings(), client)
        pipeline.build(kb)
        client.rerank_queries.clear()  # проба реранкера при сборке
        hits = pipeline.retrieve(DIALOGUE)
        assert client.rerank_queries == [dialogue_query(DIALOGUE).rerank if flag == "1" else DIALOGUE]
        assert hits
        assert (pipeline.decompose_stats["dialogue_query"] == 1) is (flag == "1")
        client.rerank_queries.clear()
        plain = "Арендная плата и неустойка за просрочку оплаты?"  # находит два фрагмента — реранкер вызывается
        pipeline.retrieve(plain)
        assert client.rerank_queries == [plain]  # без истории — как раньше
