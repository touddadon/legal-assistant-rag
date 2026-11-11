from app.models.entities import Chunk, Document
from app.retrieval.hybrid import SearchHit
from app.verification.evidence import EvidenceStatus, EvidenceSufficiencyGate


def hit(text: str, doc_id: str = "doc-1") -> SearchHit:
    document = Document(id=doc_id, title="Правила", filename="rules.txt", content_hash=doc_id, version="1", owner="default")
    chunk = Chunk(id=f"{doc_id}-chunk", document_id=doc_id, ordinal=0, text=text)
    chunk.document = document
    return SearchHit(chunk, document, 0.1)


def test_single_prohibition_is_not_a_contradiction():
    hits = [hit("Субаренда не допускается без согласия.", "a"), hit("Субаренда оформляется письменно.", "b")]
    decision = EvidenceSufficiencyGate().evaluate("Допускается ли субаренда?", hits)
    assert decision.status == EvidenceStatus.ANSWERED
    assert not decision.limitations


def test_permission_and_prohibition_are_a_contradiction():
    hits = [hit("Субаренда допускается.", "a"), hit("Субаренда не допускается.", "b")]
    decision = EvidenceSufficiencyGate().evaluate("Допускается ли субаренда?", hits)
    assert decision.status == EvidenceStatus.PARTIAL and decision.limitations


def test_overlap_on_stopwords_only_is_insufficient():
    decision = EvidenceSufficiencyGate().evaluate("Что и как в этом случае?", [hit("Что и как в банке.")])
    assert decision.status == EvidenceStatus.INSUFFICIENT_EVIDENCE


def test_one_common_word_out_of_many_is_insufficient():
    question = "Какой размер пособия по беременности и родам положен сотруднице?"
    decision = EvidenceSufficiencyGate().evaluate(question, [hit("Размер арендной платы составляет 450 000 рублей.")])
    assert decision.status == EvidenceStatus.INSUFFICIENT_EVIDENCE


def test_article_is_inherited_by_following_paragraphs():
    from app.chunking.legal import legal_chunks
    from app.ingestion.parsers import ParsedBlock

    chunks = legal_chunks([
        ParsedBlock("Статья 70. Испытание при приеме на работу"),
        ParsedBlock("Пункт 2. Срок испытания не может превышать трех месяцев."),
        ParsedBlock("Для главных бухгалтеров — шести месяцев."),
        ParsedBlock("Статья 71. Результат испытания"),
    ])
    assert [(c.article, c.paragraph) for c in chunks] == [("70", None), ("70", "2"), ("70", "2"), ("71", None)]


def test_llm_provider_uses_retrying_client(monkeypatch):
    import asyncio

    from app.core.config import settings
    from app.llm import provider
    from legal_rag.llm import LLMError

    monkeypatch.setattr(settings, "llm_base_url", "http://llm/v1")
    monkeypatch.setattr(settings, "llm_model", "m")
    monkeypatch.setattr(settings, "llm_api_key", "k")
    calls = []

    def fake_chat(self, messages, model, temperature, max_tokens):
        calls.append(self.max_retries)
        if len(calls) == 1:
            return "Ответ [doc-1-chunk]."
        raise LLMError("down")

    monkeypatch.setattr(provider.LLMClient, "chat", fake_chat)
    assert asyncio.run(provider.LLMProvider().answer("вопрос", [hit("текст")])) == "Ответ [doc-1-chunk]."
    assert asyncio.run(provider.LLMProvider().answer("вопрос", [hit("текст")])) == provider.FAILED_ANSWER
    assert calls == [3, 3]


def test_citations_are_limited_to_referenced_chunks():
    from app.rag.service import RAGService

    a, b = hit("первый", "aaaaaaaa"), hit("второй", "bbbbbbbb")
    a.chunk.id, b.chunk.id = "aaaaaaaa11", "bbbbbbbb22"
    assert RAGService.cited_hits("Вывод [bbbbbbbb22].", [a, b]) == [b]
    assert RAGService.cited_hits("Ответ без ссылок.", [a, b]) == [a, b]
