from __future__ import annotations

import math
import re
from dataclasses import dataclass
from enum import Enum

from app.retrieval.hybrid import SearchHit
from legal_rag.retrieval import tokenize

PERMITTED_RE = re.compile(r"(?<!не )\bдопускается")
FORBIDDEN_RE = re.compile(r"\bне допускается")
# Доля значимых слов вопроса (без стоп-слов, со стеммингом), которая должна встретиться во фрагменте.
MIN_TERM_OVERLAP = 0.3


class EvidenceStatus(str, Enum):
    ANSWERED = "ANSWERED"
    PARTIAL = "PARTIAL"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


@dataclass
class EvidenceDecision:
    status: EvidenceStatus
    allowed: list[SearchHit]
    missing: list[str]
    limitations: list[str]


class EvidenceSufficiencyGate:
    def evaluate(self, question: str, hits: list[SearchHit]) -> EvidenceDecision:
        if not hits:
            return EvidenceDecision(EvidenceStatus.INSUFFICIENT_EVIDENCE, [], ["релевантный документ или норма"], ["Поиск не вернул доступных фрагментов."])
        q_terms = set(tokenize(question))
        required = max(1, math.ceil(MIN_TERM_OVERLAP * len(q_terms)))
        relevant = [h for h in hits if len(q_terms & set(tokenize(h.chunk.text))) >= required]
        if not relevant:
            return EvidenceDecision(EvidenceStatus.INSUFFICIENT_EVIDENCE, [], ["подтверждение предмета вопроса"], ["Найденные фрагменты не содержат достаточного пересечения с вопросом."])
        documents = {h.document.id for h in relevant}
        texts = [h.chunk.text.lower() for h in relevant]
        contradiction = any(FORBIDDEN_RE.search(t) for t in texts) and any(PERMITTED_RE.search(t) for t in texts)
        limitations = []
        if contradiction:
            limitations.append("В доступных документах обнаружены потенциально противоречивые формулировки; требуется установить приоритет и актуальную редакцию.")
        status = EvidenceStatus.PARTIAL if contradiction or len(documents) == 1 and len(relevant) == 1 else EvidenceStatus.ANSWERED
        return EvidenceDecision(status, relevant, [], limitations)
