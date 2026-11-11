from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import re

from app.retrieval.hybrid import SearchHit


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
        q_terms = set(re.findall(r"[\wА-Яа-я]+", question.lower()))
        relevant = [h for h in hits if len(q_terms.intersection(re.findall(r"[\wА-Яа-я]+", h.chunk.text.lower()))) >= 1]
        if not relevant:
            return EvidenceDecision(EvidenceStatus.INSUFFICIENT_EVIDENCE, [], ["подтверждение предмета вопроса"], ["Найденные фрагменты не содержат достаточного пересечения с вопросом."])
        documents = {h.document.id for h in relevant}
        contradiction = any("не допускается" in h.chunk.text.lower() for h in relevant) and any("допускается" in h.chunk.text.lower() for h in relevant)
        limitations = []
        if contradiction:
            limitations.append("В доступных документах обнаружены потенциально противоречивые формулировки; требуется установить приоритет и актуальную редакцию.")
        status = EvidenceStatus.PARTIAL if contradiction or len(documents) == 1 and len(relevant) == 1 else EvidenceStatus.ANSWERED
        return EvidenceDecision(status, relevant, [], limitations)
