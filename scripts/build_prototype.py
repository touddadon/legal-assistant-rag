"""Архив финальной сдачи: исходный код прототипа из закоммиченного состояния + (по желанию) база знаний.

    python scripts/build_prototype.py [--kb ./knowledge-base] [--out dist]

Код берётся `git archive HEAD` — в архив попадает только закоммиченное (без .env, данных и индексов);
при грязном дереве сборка отказывает, как и build_submission.py. Документы из --kb кладутся в
`knowledge-base/` архива: после распаковки `docker compose up --build` поднимает сервис сразу с базой.
"""

from __future__ import annotations

import argparse
import io
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PREFIX = "legal-assistant-rag/"
KB_SUFFIXES = {".pdf", ".docx", ".txt", ".html", ".htm"}
# в архив не идёт: секреты и локальные данные (на случай, если их кто-то закоммитит)
FORBIDDEN_DIRS = ("data/", "dist/", "knowledge-base/")


def forbidden(name: str) -> bool:
    return name == ".env" or name.startswith(FORBIDDEN_DIRS)


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True).stdout


def build(kb: Path | None, out_dir: Path) -> Path:
    if git("status", "--porcelain").strip():
        raise SystemExit("Есть незакоммиченные изменения: архив собирается только из закоммиченного состояния")
    sha = git("rev-parse", "--short", "HEAD").decode().strip()
    source = zipfile.ZipFile(io.BytesIO(git("archive", "--format=zip", f"--prefix={PREFIX}", "HEAD")))
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"prototype-{sha}.zip"
    kb_files = sorted(p for p in kb.rglob("*") if p.is_file() and p.suffix.lower() in KB_SUFFIXES) if kb else []
    if kb is not None and not kb_files:
        raise SystemExit(f"В {kb} нет документов ({', '.join(sorted(KB_SUFFIXES))})")
    with zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED) as archive:
        for info in source.infolist():
            name = info.filename[len(PREFIX):]
            if forbidden(name):
                raise SystemExit(f"В коммите есть {name} — такие файлы в архив сдачи не кладутся")
            archive.writestr(info, source.read(info))
        for file in kb_files:
            archive.write(file, f"{PREFIX}knowledge-base/{file.relative_to(kb)}")
    print(f"{target} — код {sha}, документов базы знаний: {len(kb_files)}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kb", type=Path, help="каталог с документами базы знаний (кладётся в knowledge-base/)")
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    try:
        build(args.kb, args.out)
    except subprocess.CalledProcessError as exc:
        sys.exit(f"git: {exc.stderr.decode().strip()}")


if __name__ == "__main__":
    main()
