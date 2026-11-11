from datetime import date

from app.chunking.legal import legal_chunks
from app.ingestion.parsers import ParsedBlock, parse_document
from app.retrieval.embeddings import HashEmbeddingProvider
from app.verification.evidence import EvidenceSufficiencyGate, EvidenceStatus


def test_txt_parser_and_article_chunking():
    parsed = parse_document("law.txt", "Статья 1. Банк вправе запросить документ.\nПункт 2. Срок равен 10 дням.".encode())
    chunks = legal_chunks(parsed.blocks)
    assert chunks[0].article == "1"
    assert "Банк" in chunks[0].text


def test_long_chunk_has_overlap():
    chunks = legal_chunks([ParsedBlock(" ".join(["слово"] * 1800))], target_words=100, overlap_words=20)
    assert len(chunks) > 10
    assert chunks[0].text.split()[-20:] == chunks[1].text.split()[:20]


def test_embedding_is_deterministic():
    provider = HashEmbeddingProvider(32)
    assert (provider.embed(["статья банка"]) == provider.embed(["статья банка"])).all()


def test_empty_evidence_is_refused():
    decision = EvidenceSufficiencyGate().evaluate("Какая норма?", [])
    assert decision.status == EvidenceStatus.INSUFFICIENT_EVIDENCE
    assert decision.missing
