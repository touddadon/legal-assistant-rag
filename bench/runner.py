"""Команды бенчмарка: run (ответы + судья), judge (пересудить готовые ответы), compare (две версии).

    python -m bench run --label v0 --demo-dir ~/Downloads/Данные
    python -m bench judge bench/runs/v0 --label v0-rejudge
    python -m bench compare bench/runs/v0 bench/runs/v1

Ключи и модели — из окружения или .env (LLM_BASE_URL, LLM_API_KEY, LLM_MODEL; судья — JUDGE_MODEL,
по умолчанию та же модель). Результаты — в bench/runs/<label>/ (не коммитятся).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime
from pathlib import Path

from dotenv import dotenv_values

from legal_rag.config import Settings
from legal_rag.kb import KB_NAMES, load_documents
from legal_rag.llm import LLMClient

from .cases import Case, load_cases
from .judge import CaseResult, judge_case, summarize
from .traps import check, load_traps, report

ROOT = Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "bench" / "runs"
ENV_SKIP = {"DATA_DIR", "INDEX_DIR", "API_KEY"}  # переменные сервиса app/, сабмиту они не нужны
KNOBS_PREFIXES = ("RAG_", "LLM_MODEL", "GEN_MODEL", "OPENAI_MODEL", "EMB_MODEL", "RERANKER_MODEL", "TEMPERATURE", "MAX_TOKENS", "MAX_WORKERS", "JUDGE_MODEL")


def load_env() -> None:
    """Подхватывает .env, не перекрывая уже заданное окружение."""
    for key, value in dotenv_values(ROOT / ".env").items():
        if value and key not in ENV_SKIP and key not in os.environ:
            os.environ[key] = value


def git_state() -> dict:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True).stdout.strip()

    return {"commit": git("rev-parse", "--short", "HEAD"), "branch": git("branch", "--show-current"), "dirty": bool(git("status", "--porcelain"))}


def find_kb(kb: Path | None, demo_dir: Path | None) -> Path:
    candidates = [kb] if kb else []
    candidates += [Path(os.environ["BENCH_KB"])] if os.environ.get("BENCH_KB") else []
    candidates += [demo_dir / name for name in KB_NAMES] if demo_dir else []
    for path in candidates:
        if path and path.exists():
            return path
    raise SystemExit("Не найдена база знаний: укажите --kb, BENCH_KB или --demo-dir с knowledge-base.zip")


def read_answers(path: Path) -> dict[str, str]:
    with path.open(encoding="utf-8", newline="") as f:
        return {row["id"]: row["answer"] for row in csv.DictReader(f)}


def generate(cases: list[Case], kb: Path, out: Path) -> float:
    """Запускает solution.py как на платформе: DATA_DIR с questions.csv и базой -> answers.csv."""
    data = out / "data"
    data.mkdir(parents=True, exist_ok=True)
    with (data / "questions.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerow(["id", "question"])
        writer.writerows((c.id, c.question) for c in cases)
    shutil.copyfile(kb, data / "knowledge-base.zip")
    started = time.monotonic()
    with (out / "solution.log").open("w", encoding="utf-8") as log:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "solution.py"), "--data-dir", str(data), "--output", str(out / "answers.csv")],
            cwd=out, stdout=log, stderr=subprocess.STDOUT, env=os.environ.copy(),
        )
    elapsed = time.monotonic() - started
    tail = (out / "solution.log").read_text(encoding="utf-8").strip().splitlines()[-3:]
    print("\n".join(f"  solution.py | {line}" for line in tail), flush=True)
    if proc.returncode != 0:
        raise SystemExit(f"solution.py завершился с кодом {proc.returncode}, см. {out / 'solution.log'}")
    return elapsed


def judge_all(
    cases: list[Case], answers: dict[str, str], baselines: dict[str, str], kb: Path, model: str, workers: int, today: date
) -> list[CaseResult]:
    settings = Settings()
    client = LLMClient(settings.base_url, settings.api_key, timeout=180.0, max_retries=3)
    client.chat_extra = {"response_format": {"type": "json_object"}}  # если прокси не примет — клиент отключит
    docs = load_documents(kb)

    def chat(messages: list[dict]) -> str:
        # с запасом: модель может рассуждать до ответа, а пустой ответ — ошибка судьи
        return client.chat(messages, model, temperature=0.0, max_tokens=6000)

    def one(case: Case) -> CaseResult:
        return judge_case(chat, case, answers.get(case.id, ""), baselines.get(case.id, case.golden), docs, today=today)

    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(one, cases))
    finally:
        client.close()


def _pct(value: float) -> str:
    return f"{value:.3f}"


def _summary_rows(results: list[CaseResult], key) -> list[str]:
    groups: dict[str, list[CaseResult]] = defaultdict(list)
    for r in results:
        groups[key(r)].append(r)
    rows = []
    for name, group in sorted(groups.items()):
        s = summarize(group)
        rows.append(
            f"| {name} | {s['questions']} | {_pct(s['score'])} | {_pct(s['match_rate'])} | {s['wins']}/{s['ties']}/{s['losses']} "
            f"| {s['fabricated']} | {s['avg_words']:.0f} |"
        )
    return rows


def write_report(out: Path, meta: dict, results: list[CaseResult]) -> dict:
    summary = summarize(results)
    (out / "summary.json").write_text(json.dumps({"meta": meta, "summary": summary}, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "judged.jsonl").open("w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(r.to_dict(), ensure_ascii=False) + "\n")

    header = "| Группа | Вопросов | Score | MatchRate | Победы/ничьи/поражения | С выдумкой | Слов в среднем |\n| --- | --- | --- | --- | --- | --- | --- |"
    lines = [
        f"# Бенчмарк: {meta['label']}",
        "",
        f"Коммит `{meta['git']['commit']}` ({meta['git']['branch']}{', есть незакоммиченные правки' if meta['git']['dirty'] else ''}), "
        f"набор `{meta['split']}`, модель `{meta['model']}`, судья `{meta['judge_model']}`, baseline — {meta['baseline']}.",
        "",
        f"**Score {_pct(summary['score'])}** = 0.7 × MatchRate {_pct(summary['match_rate'])} + 0.3 × WinRate {_pct(summary['win_rate'])}. "
        f"Вопросов {summary['questions']}, ошибок судьи {summary['judge_errors']}, с выдумкой {summary['fabricated']}, "
        f"слов в ответе в среднем {summary['avg_words']:.0f}."
        + (f" Генерация заняла {meta['generation_sec']:.0f} с." if meta.get("generation_sec") else ""),
        "",
        "## По типам вопросов",
        "",
        header,
        *_summary_rows(results, lambda r: r.type),
        "",
        "## По источнику вопросов",
        "",
        header,
        *_summary_rows(results, lambda r: "демо организаторов" if r.origin == "demo" else "наши"),
        "",
        "## Проигранные вопросы и выдумки",
        "",
    ]
    bad = sorted((r for r in results if r.score is None or r.score < 0.5 or r.fabricated), key=lambda r: (r.score is not None, r.score or 0))
    if not bad:
        lines.append("Нет.")
    for r in bad:
        score = "ошибка судьи" if r.score is None else _pct(r.score)
        lines += [f"### {r.id} · {r.type} · {score}", "", f"**Вопрос.** {r.question}", "", f"**Наш ответ** ({len(r.answer.split())} слов). {r.answer}", "", f"**Эталон.** {r.golden}", ""]
        if r.error:
            lines += [f"Ошибка судьи: {r.error}", ""]
        for i, rnd in enumerate(r.rounds, 1):
            fab = f" Выдумки в нашем ответе: {'; '.join(rnd.fabrications_ours)}." if rnd.fabrications_ours else ""
            lines.append(f"- Раунд {i} (наш ответ — {rnd.ours_position}): `{rnd.verdict}` → {rnd.score}. {rnd.reason}{fab}")
        lines.append("")
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    return summary


def print_summary(label: str, summary: dict, out: Path) -> None:
    print(
        f"\n{label}: Score {_pct(summary['score'])} (MatchRate {_pct(summary['match_rate'])}, WinRate {_pct(summary['win_rate'])}); "
        f"победы/ничьи/поражения {summary['wins']}/{summary['ties']}/{summary['losses']}, с выдумкой {summary['fabricated']}, "
        f"ошибок судьи {summary['judge_errors']}, слов {summary['avg_words']:.0f}\nОтчёт: {out / 'report.md'}",
        flush=True,
    )


def new_run_dir(label: str, force: bool) -> Path:
    out = RUNS_DIR / label
    if out.exists():
        if not force:
            raise SystemExit(f"{out} уже есть: выберите другой --label или добавьте --force")
        shutil.rmtree(out)
    out.mkdir(parents=True)
    return out


def baseline_answers(path: Path | None) -> tuple[dict[str, str], str]:
    if path is None:
        return {}, "эталонный ответ"
    return read_answers(path / "answers.csv"), f"ответы прогона `{path.name}`"


def cmd_run(args: argparse.Namespace) -> None:
    demo_dir = args.demo_dir or (Path(os.environ["BENCH_DEMO_DIR"]) if os.environ.get("BENCH_DEMO_DIR") else None)
    cases = load_cases(demo_dir.expanduser() if demo_dir else None, args.split)
    if args.only:
        wanted = set(args.only.split(","))
        cases = [c for c in cases if c.id in wanted]
    if not cases:
        raise SystemExit("Нет вопросов для прогона")
    kb = find_kb(args.kb, demo_dir.expanduser() if demo_dir else None)
    out = new_run_dir(args.label, args.force)
    settings = Settings()
    judge_model = args.judge_model or os.environ.get("JUDGE_MODEL") or settings.model
    print(f"{len(cases)} вопросов ({args.split}), модель {settings.model}, судья {judge_model} -> {out}", flush=True)
    generation_sec = generate(cases, kb, out)
    baselines, baseline_name = baseline_answers(args.baseline)
    meta = {
        "label": args.label, "created": datetime.now().isoformat(timespec="seconds"), "git": git_state(), "split": args.split,
        "model": settings.model, "judge_model": judge_model, "baseline": baseline_name, "generation_sec": generation_sec,
        "kb": str(kb), "knobs": {k: v for k, v in os.environ.items() if k.startswith(KNOBS_PREFIXES)},
        "case_ids": [c.id for c in cases],
    }
    if args.skip_judge:
        (out / "summary.json").write_text(json.dumps({"meta": meta}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Ответы: {out / 'answers.csv'} (судья пропущен)")
        return
    results = judge_all(cases, read_answers(out / "answers.csv"), baselines, kb, judge_model, args.workers, date.today())
    print_summary(args.label, write_report(out, meta, results), out)


def cmd_traps(args: argparse.Namespace) -> None:
    traps = load_traps()
    if args.only:
        wanted = set(args.only.split(","))
        traps = [t for t in traps if t.id in wanted]
    if not traps:
        raise SystemExit("Нет ловушек для прогона")
    demo_dir = args.demo_dir or (Path(os.environ["BENCH_DEMO_DIR"]) if os.environ.get("BENCH_DEMO_DIR") else None)
    kb = find_kb(args.kb, demo_dir.expanduser() if demo_dir else None)
    out = new_run_dir(args.label, args.force)
    print(f"{len(traps)} ловушек, модель {Settings().model} -> {out}", flush=True)
    generation_sec = generate(traps, kb, out)  # type: ignore[arg-type]  # нужны только id и question
    answers = read_answers(out / "answers.csv")
    results = [check(t, answers.get(t.id, "")) for t in traps]
    meta = {
        "label": args.label, "created": datetime.now().isoformat(timespec="seconds"), "git": git_state(),
        "generation_sec": generation_sec, "kb": str(kb),
        "knobs": {k: v for k, v in os.environ.items() if k.startswith(KNOBS_PREFIXES)},
        "case_ids": [t.id for t in traps], "passed": sum(r.ok for r in results), "total": len(results),
    }
    (out / "summary.json").write_text(json.dumps({"meta": meta}, ensure_ascii=False, indent=2), encoding="utf-8")
    text = report(results)
    (out / "report.md").write_text(text, encoding="utf-8")
    for r in results:
        if not r.ok:
            print(f"  FAIL {r.trap.id}: не нашлось {r.missing}, запрещённое {r.forbidden}")
    print(f"{args.label}: ловушки {meta['passed']}/{meta['total']}\nОтчёт: {out / 'report.md'}")


def cmd_judge(args: argparse.Namespace) -> None:
    source = args.run_dir
    meta = json.loads((source / "summary.json").read_text(encoding="utf-8"))["meta"]
    answered_on = date.fromisoformat(meta["created"][:10])  # дата, которую видел solution.py при генерации ответов
    demo_dir = args.demo_dir or (Path(os.environ["BENCH_DEMO_DIR"]) if os.environ.get("BENCH_DEMO_DIR") else None)
    by_id = {c.id: c for c in load_cases(demo_dir.expanduser() if demo_dir else None, "all")}
    missing = [i for i in meta["case_ids"] if i not in by_id]
    if missing:
        raise SystemExit(f"Нет вопросов {missing[:5]}: укажите --demo-dir для демо-вопросов")
    cases = [by_id[i] for i in meta["case_ids"]]
    kb = Path(meta["kb"]) if Path(meta["kb"]).exists() else find_kb(args.kb, demo_dir)
    out = new_run_dir(args.label, args.force)
    shutil.copyfile(source / "answers.csv", out / "answers.csv")
    judge_model = args.judge_model or os.environ.get("JUDGE_MODEL") or Settings().model
    baselines, baseline_name = baseline_answers(args.baseline)
    meta = {**meta, "label": args.label, "created": datetime.now().isoformat(timespec="seconds"), "judge_model": judge_model,
            "baseline": baseline_name, "answers_from": source.name, "generation_sec": None}
    results = judge_all(cases, read_answers(out / "answers.csv"), baselines, kb, judge_model, args.workers, answered_on)
    print_summary(args.label, write_report(out, meta, results), out)


def load_judged(run_dir: Path) -> dict[str, CaseResult]:
    with (run_dir / "judged.jsonl").open(encoding="utf-8") as f:
        return {r.id: r for r in (CaseResult.from_dict(json.loads(line)) for line in f if line.strip())}


def cmd_compare(args: argparse.Namespace) -> None:
    a, b = load_judged(args.run_a), load_judged(args.run_b)
    common = [i for i in a if i in b]
    sa, sb = summarize([a[i] for i in common]), summarize([b[i] for i in common])
    print(f"Общих вопросов: {len(common)} ({args.run_a.name} -> {args.run_b.name})\n")
    print(f"{'метрика':<14}{args.run_a.name:>14}{args.run_b.name:>14}{'разница':>10}")
    for key in ("score", "match_rate", "win_rate", "wins", "losses", "fabricated", "judge_errors", "avg_words"):
        va, vb = sa[key], sb[key]
        fmt = "{:>14.3f}" if isinstance(va, float) else "{:>14}"
        print(f"{key:<14}" + fmt.format(va) + fmt.format(vb) + f"{vb - va:>+10.3f}")
    changed = [(i, a[i].score, b[i].score) for i in common if a[i].score is not None and b[i].score is not None and abs(b[i].score - a[i].score) >= 0.25]
    if changed:
        print("\nВопросы, где балл изменился на 0.25 и больше:")
        for qid, va, vb in sorted(changed, key=lambda x: x[2] - x[1]):
            print(f"  {qid:<5} {a[qid].type:<16} {va:.3f} -> {vb:.3f}")


def main(argv: list[str] | None = None) -> None:
    load_env()
    parser = argparse.ArgumentParser(prog="python -m bench", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--label", required=True, help="имя прогона: каталог bench/runs/<label>")
        p.add_argument("--demo-dir", type=Path, help="каталог с demo_questions.csv, demo_output.csv и базой (или BENCH_DEMO_DIR)")
        p.add_argument("--kb", type=Path, help="архив базы знаний (или BENCH_KB); по умолчанию из --demo-dir")
        p.add_argument("--baseline", type=Path, help="каталог прогона, чьи ответы считать baseline (по умолчанию — эталон)")
        p.add_argument("--judge-model", help="модель судьи (или JUDGE_MODEL; по умолчанию LLM_MODEL)")
        p.add_argument("--workers", type=int, default=int(os.environ.get("BENCH_WORKERS", "4")), help="параллельных запросов к судье")
        p.add_argument("--force", action="store_true", help="перезаписать существующий прогон")

    run = sub.add_parser("run", help="ответить на вопросы через solution.py и оценить судьёй")
    common(run)
    run.add_argument("--split", default="dev", choices=["dev", "holdout", "all"])
    run.add_argument("--only", help="только эти id через запятую")
    run.add_argument("--skip-judge", action="store_true", help="только ответы, без судьи")
    run.set_defaults(func=cmd_run)

    judge = sub.add_parser("judge", help="заново оценить ответы готового прогона (например, чтобы измерить шум судьи)")
    judge.add_argument("run_dir", type=Path)
    common(judge)
    judge.set_defaults(func=cmd_judge)

    traps = sub.add_parser("traps", help="ловушки из bench/traps.yaml: ответы через solution.py, проверка регулярками без судьи")
    traps.add_argument("--label", required=True, help="имя прогона: каталог bench/runs/<label>")
    traps.add_argument("--demo-dir", type=Path, help="каталог с базой знаний (или BENCH_DEMO_DIR)")
    traps.add_argument("--kb", type=Path, help="архив базы знаний (или BENCH_KB); по умолчанию из --demo-dir")
    traps.add_argument("--only", help="только эти id через запятую")
    traps.add_argument("--force", action="store_true", help="перезаписать существующий прогон")
    traps.set_defaults(func=cmd_traps)

    compare = sub.add_parser("compare", help="сравнить два прогона по общим вопросам")
    compare.add_argument("run_a", type=Path)
    compare.add_argument("run_b", type=Path)
    compare.set_defaults(func=cmd_compare)

    args = parser.parse_args(argv)
    args.func(args)
