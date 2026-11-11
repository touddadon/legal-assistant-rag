from bench.judge import CaseResult, Round
from bench.runner import load_judged, write_report


def result(qid, score, fabricated=False, answer="один два три"):
    rnd = Round("B", "A=B", ["выдумка"] if fabricated else [], [], "причина", score)
    return CaseResult(qid, "answer", "dev", "own", "Вопрос?", "Эталон.", answer, "Эталон.", rounds=[rnd, rnd])


def test_report_lists_losses_and_roundtrips(tmp_path):
    meta = {"label": "v0", "git": {"commit": "abc", "branch": "b", "dirty": False}, "split": "dev",
            "model": "m", "judge_model": "j", "baseline": "эталонный ответ", "generation_sec": 12.0}
    results = [result("a1", 0.5), result("a2", 0.25), result("a3", 0.75, fabricated=True)]
    summary = write_report(tmp_path, meta, results)
    report = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert summary["fabricated"] == 1 and summary["losses"] == 2
    assert "### a3" in report and "### a2" in report and "### a1" not in report
    assert "Выдумки в нашем ответе: выдумка" in report
    assert {k: v.score for k, v in load_judged(tmp_path).items()} == {"a1": 0.5, "a2": 0.25, "a3": 0.0}
