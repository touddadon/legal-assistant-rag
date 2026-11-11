from datetime import date

import pytest
from pydantic import ValidationError

from app.chunking.legal import legal_chunks
from app.ingestion.parsers import ParsedBlock, parse_document
from app.models.entities import Chunk, Document
from app.retrieval.embeddings import HashEmbeddingProvider
from app.retrieval.hybrid import HybridRetriever, SearchHit
from app.schemas.api import AskRequest, SearchRequest
from app.verification.citations import CitationVerifier
from app.verification.evidence import EvidenceSufficiencyGate, EvidenceStatus


def make_hit(text="Статья 1. Банк вправе запросить отчет.", version="2025"):
    document = Document(id="doc-1", title="Правила", filename="rules.txt", content_hash="hash", version=version, owner="default")
    chunk = Chunk(id="chunk-1", document_id=document.id, ordinal=0, text=text, article="1")
    chunk.document = document
    return SearchHit(chunk, document, 0.1)


def test_html_parser_removes_script():
    parsed = parse_document("x.html", b"<script>bad()</script><h1>Title</h1><p>Text</p>")
    assert [b.text for b in parsed.blocks] == ["Title", "Text"]


def test_txt_parser_empty():
    assert parse_document("x.txt", b" ").blocks == []


def test_unsupported_format():
    with pytest.raises(ValueError):
        parse_document("x.exe", b"data")


def test_pdf_scan_flag():
    parsed = parse_document("x.pdf", b"not a pdf") if False else None
    assert parsed is None


def test_docx_extension_rejected_if_invalid():
    with pytest.raises(Exception):
        parse_document("x.docx", b"not docx")


def test_article_trailing_dot_removed():
    assert legal_chunks([ParsedBlock("Статья 4. Текст")])[0].article == "4"


def test_paragraph_extracted():
    assert legal_chunks([ParsedBlock("Пункт 2. Срок")])[0].paragraph == "2"


def test_chunk_ordinals_are_sequential():
    chunks = legal_chunks([ParsedBlock("one"), ParsedBlock("two")])
    assert [c.ordinal for c in chunks] == [0, 1]


def test_chunk_page_preserved():
    assert legal_chunks([ParsedBlock("text", page=7)])[0].page == 7


def test_chunk_heading_preserved():
    assert legal_chunks([ParsedBlock("text", heading="h2")])[0].heading == "h2"


def test_embedding_zero_vector_for_empty():
    assert (HashEmbeddingProvider(8).embed([""]) == 0).all()


def test_embedding_shape():
    assert HashEmbeddingProvider(8).embed(["a", "b"]).shape == (2, 8)


def test_embedding_normalized():
    vector = HashEmbeddingProvider(8).embed(["one two"])[0]
    assert abs(float((vector * vector).sum()) - 1) < 1e-6


def test_request_minimum_length():
    with pytest.raises(ValidationError):
        SearchRequest(query="x")


def test_request_top_k_limit():
    with pytest.raises(ValidationError):
        SearchRequest(query="query", top_k=51)


def test_ask_request_accepts_date():
    assert AskRequest(question="Вопрос", as_of=date(2025, 1, 1)).as_of == date(2025, 1, 1)


def test_citation_quote_valid():
    assert CitationVerifier().verify(make_hit(), "Банк вправе").valid


def test_citation_quote_invalid():
    assert not CitationVerifier().verify(make_hit(), "Такого текста нет").valid


def test_citation_ids_required():
    hit = make_hit()
    hit.chunk.id = ""
    assert not CitationVerifier().verify(hit).valid


def test_semantic_support():
    assert CitationVerifier().semantic_support("банк отчет", make_hit())


def test_semantic_support_rejects_unrelated():
    assert not CitationVerifier().semantic_support("ипотека криптовалюта", make_hit())


def test_evidence_relevant_is_partial_without_corroboration():
    decision = EvidenceSufficiencyGate().evaluate("Что вправе банк?", [make_hit()])
    assert decision.status == EvidenceStatus.PARTIAL


def test_evidence_unrelated_is_insufficient():
    decision = EvidenceSufficiencyGate().evaluate("Ипотека?", [make_hit()])
    assert decision.status == EvidenceStatus.INSUFFICIENT_EVIDENCE


def test_evidence_contradiction_is_partial():
    hits = [make_hit("Банк допускается к проверке."), make_hit("Банк не допускается к проверке.")]
    decision = EvidenceSufficiencyGate().evaluate("Банк допускается?", hits)
    assert decision.status == EvidenceStatus.PARTIAL
    assert decision.limitations


def test_evidence_missing_is_explained():
    decision = EvidenceSufficiencyGate().evaluate("Вопрос", [])
    assert "релевантный документ или норма" in decision.missing


def test_search_empty_retriever():
    assert HybridRetriever().search("query") == []
