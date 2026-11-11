from __future__ import annotations

from dataclasses import dataclass

from app.retrieval.hybrid import SearchHit


@dataclass
class CitationCheck:
    valid: bool
    reason: str = ""


class CitationVerifier:
    def verify(self, hit: SearchHit, quote: str | None = None) -> CitationCheck:
        if not hit.chunk.id or not hit.document.id:
            return CitationCheck(False, "Отсутствует идентификатор источника.")
        if quote is not None and quote.strip() not in hit.chunk.text:
            return CitationCheck(False, "Цитата отсутствует в исходном фрагменте.")
        return CitationCheck(True)

    def semantic_support(self, claim: str, hit: SearchHit) -> bool:
        claim_terms = set(claim.lower().split())
        text_terms = set(hit.chunk.text.lower().split())
        return bool(claim_terms.intersection(text_terms))
