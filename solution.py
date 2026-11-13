"""Точка входа сабмита: DATA_DIR/questions.csv + база знаний -> ./submission.csv.

На платформе запускается без аргументов. Локально:
    python solution.py --data-dir path/to/data --sample 4 --output /tmp/submission.csv

В ZIP модули legal_rag превращаются в плоские legal_rag_*.py (scripts/build_submission.py).
"""

from __future__ import annotations

import argparse
import os
import random
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

from legal_rag.config import Settings
from legal_rag.kb import KB_NAMES, find_input
from legal_rag.llm import LLMClient
from legal_rag.pipeline import RAGPipeline
from legal_rag.prompting import FALLBACK_ANSWER
from legal_rag.submission import read_questions, validate_submission, write_submission


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, help="каталог с questions.csv и базой знаний (по умолчанию DATA_DIR)")
    parser.add_argument("--output", type=Path, default=Path("submission.csv"))
    parser.add_argument("--limit", type=int, help="ответить только на первые N вопросов (локальная отладка)")
    parser.add_argument("--sample", type=int, help="ответить на N случайных вопросов (быстрая локальная проверка)")
    parser.add_argument("--seed", type=int, help="seed для --sample, чтобы повторить ту же выборку")
    return parser.parse_args()


def main() -> int:
    started = time.monotonic()
    args = parse_args()
    settings = Settings()
    if args.data_dir:
        settings.data_dir = args.data_dir
    deadline = started + settings.time_budget_sec
    print(f"Настройки: {settings.summary()}", flush=True)

    questions = read_questions(find_input(settings.data_dir, "questions.csv"))
    if args.limit:
        questions = questions[: args.limit]
    if args.sample and args.sample < len(questions):
        seed = args.seed if args.seed is not None else random.randrange(10_000)
        picked = set(random.Random(seed).sample(range(len(questions)), args.sample))
        questions = [q for i, q in enumerate(questions) if i in picked]
        print(f"Случайная выборка --sample {args.sample} --seed {seed}: id {[qid for qid, _ in questions]}", flush=True)
    answers = {qid: FALLBACK_ANSWER for qid, _ in questions}

    def save() -> None:
        write_submission(args.output, [(qid, answers[qid]) for qid, _ in questions])

    save()  # даже при падении дальше на платформе останется корректный файл

    client = LLMClient(
        settings.base_url,
        settings.api_key,
        timeout=settings.request_timeout,
        max_retries=settings.max_retries,
        deadline=deadline,
        embed_key=settings.embed_key,
        rerank_key=settings.rerank_key,
    )
    if settings.reasoning_effort:
        client.chat_extra = {"reasoning_effort": settings.reasoning_effort}
    pipeline = RAGPipeline(settings, client)
    pipeline.build(find_input(settings.data_dir, *KB_NAMES))
    print(f"Вопросов: {len(questions)}; индекс готов за {time.monotonic() - started:.0f} c", flush=True)

    def work(qid: str, question: str) -> tuple[str, str | None]:
        try:
            if time.monotonic() > deadline:  # бюджет исчерпан: цитата из базы вместо заглушки
                return qid, pipeline.answer_without_llm(question)
            return qid, pipeline.answer(question)
        except Exception as exc:  # один вопрос не должен ронять прогон
            print(f"Вопрос {qid}: {type(exc).__name__}: {exc}", file=sys.stderr, flush=True)
            return qid, None

    failed = 0
    pool = ThreadPoolExecutor(max_workers=settings.max_workers)
    pending = {pool.submit(work, qid, q) for qid, q in questions}
    done_count = 0
    hard_stop = deadline + settings.request_timeout + 10
    while pending and time.monotonic() < hard_stop:
        done, pending = wait(pending, timeout=max(1.0, hard_stop - time.monotonic()), return_when=FIRST_COMPLETED)
        for future in done:
            qid, answer = future.result()
            done_count += 1
            if answer:
                answers[qid] = answer
            else:
                failed += 1
            if done_count % 10 == 0 or not pending:
                save()
                print(f"Готово {done_count}/{len(questions)} за {time.monotonic() - started:.0f} c", flush=True)
    save()

    errors = validate_submission(args.output, [qid for qid, _ in questions])
    print(
        f"{args.output}: {len(questions)} ответов, заглушек {failed + len(pending)}, "
        f"время {time.monotonic() - started:.0f} c, формат: {'OK' if not errors else errors}",
        flush=True,
    )
    print(f"Как получены ответы: {dict(pipeline.outcomes)}", flush=True)
    if settings.decompose or settings.answer_check:
        print(f"Декомпозиция и проверка ссылок: {dict(pipeline.decompose_stats)}", flush=True)
    if settings.rerank:
        print(f"Реранкер ({pipeline.reranker_model}): {dict(pipeline.rerank_stats)}", flush=True)
    if pending:  # зависшие запросы не должны держать процесс после записи файла
        os._exit(0)
    pool.shutdown(wait=False)
    client.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
