"""Поисковые запросы для вопроса с историей диалога (RAG_DIALOGUE_QUERY).

Вся история одним запросом на длинных диалогах тонет в прошлых темах: на bench-диалогах, удлинённых
восемью посторонними обменами (~2800 символов), нужный пункт попадал в контекст в 17 из 23 случаев.
Только последняя реплика теряет то, на что она ссылается («а у второго поставщика?»): 19 из 23.
Поэтому история не отсекается, а получает меньший вес: пул собирается взвешенным RRF по последней
реплике, окну из последних реплик и всему диалогу, а реранкер видит только окно — длинный запрос
сбивает его сильнее всего. Так — 23 из 23 и на коротких, и на длинных диалогах.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

TURN_RE = re.compile(r"^(Пользователь|Ассистент):\s*", re.M)
LAST_WEIGHT = 2.0  # последняя реплика пользователя — о чём спрашивают сейчас
WINDOW_WEIGHT = 1.0  # окно — к чему отсылает последняя реплика
FULL_WEIGHT = 0.5  # весь диалог — давно названные договор или контрагент
WINDOW_TURNS = 3  # предыдущая реплика пользователя, ответ ассистента, последняя реплика
WINDOW_MAX_CHARS = 2000


@dataclass
class DialogueQuery:
    weighted: list[tuple[str, float]]  # (запрос, вес) для взвешенного RRF
    rerank: str  # запрос для реранкера


def split_turns(question: str) -> list[tuple[str, str]]:
    """[(«Пользователь» | «Ассистент», текст реплики)]; текст без разметки ролей — пустой список."""
    parts = TURN_RE.split(question.strip())
    return [(parts[i], parts[i + 1].strip()) for i in range(1, len(parts) - 1, 2)]


def dialogue_query(question: str) -> DialogueQuery | None:
    """Запросы для диалога; None — вопрос без истории (ищем по нему как есть)."""
    turns = split_turns(question)
    if len(turns) < 2 or turns[-1][0] != "Пользователь" or not turns[-1][1]:
        return None
    last = turns[-1][1]
    window = "\n".join(f"{role}: {text}" for role, text in turns[-WINDOW_TURNS:])
    if len(window) > WINDOW_MAX_CHARS:  # длинный ответ ассистента: последнюю реплику сохраняем целиком
        window = window[-WINDOW_MAX_CHARS:]
    return DialogueQuery([(last, LAST_WEIGHT), (window, WINDOW_WEIGHT), (question, FULL_WEIGHT)], window)
