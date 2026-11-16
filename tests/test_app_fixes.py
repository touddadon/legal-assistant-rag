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

    def fake_chat(self, messages, model, temperature, max_tokens, *, extra=None):
        calls.append((self.max_retries, extra["response_format"]["type"]))
        if len(calls) == 1:
            return '{"answer": "Ответ.", "sources": [{"fragment": 1, "quote": "текст"}]}'
        raise LLMError("down")

    monkeypatch.setattr(provider.LLMClient, "chat", fake_chat)
    first = asyncio.run(provider.LLMProvider().answer("вопрос", [hit("текст")]))
    assert (first.text, first.sources) == ("Ответ.", [(0, "текст")])
    failed = asyncio.run(provider.LLMProvider().answer("вопрос", [hit("текст")]))
    assert (failed.text, failed.sources) == (provider.FAILED_ANSWER, [(0, "")])
    assert calls == [(3, "json_schema"), (3, "json_schema")]


def test_parse_answer_takes_json_from_fences_and_drops_bad_sources():
    from app.llm.provider import parse_answer

    raw = """```json
{"answer": "Срок — 5-е число [2].", "sources": [{"fragment": 2, "quote": "не позднее 5-го"}, {"fragment": 9, "quote": "x"}, {"fragment": "a"}, {"fragment": 2, "quote": "не позднее 5-го"}]}
```"""
    result = parse_answer(raw, fragments=3)
    assert result.text == "Срок — 5-е число."
    assert result.sources == [(1, "не позднее 5-го")]


def test_parse_answer_without_json_keeps_text_without_ids():
    from app.llm.provider import parse_answer

    result = parse_answer("Срок оплаты — 5-е число [40f20cb26c6d432a].", fragments=1)
    assert (result.text, result.sources) == ("Срок оплаты — 5-е число.", [])


def test_quote_is_verified_against_fragment_text():
    from app.rag.service import quote_in_text

    text = "3.2. Арендная плата вносится ежемесячно,\nне позднее 5-го числа текущего месяца."
    assert quote_in_text("«арендная плата вносится ежемесячно, не позднее 5-го числа»", text)
    assert quote_in_text("Арендная плата вносится … текущего месяца", text)
    assert not quote_in_text("не позднее 10-го числа", text)
    assert not quote_in_text("", text)


def test_citations_come_from_model_sources_and_unverified_quote_is_not_shown():
    from app.llm.provider import StructuredAnswer
    from app.rag.service import RAGService

    a, b = hit("первый фрагмент", "aaaaaaaa"), hit("второй фрагмент о сроке оплаты", "bbbbbbbb")
    a.chunk.id, b.chunk.id = "aaaaaaaa11", "bbbbbbbb22"
    service = RAGService(None)
    citations = service.citations(StructuredAnswer("Ответ.", [(1, "о сроке оплаты"), (0, "выдуманная цитата")]), [a, b])
    assert [(c.chunk_id, c.exact_quote, c.quote_verified) for c in citations] == [
        ("bbbbbbbb22", "о сроке оплаты", True),
        ("aaaaaaaa11", "первый фрагмент", False),
    ]
    assert citations[0].fragment == "второй фрагмент о сроке оплаты"


def test_dialogue_search_query_adds_previous_user_turns():
    from app.rag.service import dialogue_search_query

    history = [("user", "первый"), ("assistant", "ответ"), ("user", "второй"), ("assistant", "ответ"), ("user", "третий")]
    assert dialogue_search_query("а у него?", history) == "второй\nтретий\nа у него?"
    assert dialogue_search_query("вопрос", []) == "вопрос"


def test_merge_hits_alternates_without_duplicates():
    from app.rag.service import merge_hits

    a, b, c = hit("a", "aaaaaaaa"), hit("b", "bbbbbbbb"), hit("c", "cccccccc")
    assert merge_hits([a, b], [c, a], 3) == [a, c, b]


def test_messages_carry_history_and_evidence_goes_with_last_question():
    from app.llm.provider import build_messages

    messages = build_messages("а у второго?", [hit("текст фрагмента")], [("user", "срок у первого?"), ("assistant", "5 дней")])
    assert [m["role"] for m in messages] == ["system", "user", "assistant", "user"]
    assert messages[1]["content"] == "срок у первого?"
    assert "[1] Правила\nтекст фрагмента" in messages[-1]["content"]
    assert messages[-1]["content"].endswith("Вопрос: а у второго?")
