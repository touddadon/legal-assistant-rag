"""Сборка ZIP-сабмита: плоские корневые модули + requirements.txt.

Платформа переносит только корневые .py и requirements.txt, поэтому пакет legal_rag
превращается в модули legal_rag_<имя>.py, а импорты переписываются:
    from .kb import X          -> from legal_rag_kb import X
    from legal_rag.kb import X -> from legal_rag_kb import X

Запуск:  python scripts/build_submission.py            # dist/submission-<commit>.zip
         python scripts/build_submission.py --allow-dirty  # только для отладки, не для сабмита
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = "legal_rag"
IMPORT_RE = re.compile(rf"^(\s*)from\s+(?:\.|{PACKAGE}\.)(\w+)\s+import\s", re.M)


def flatten(source: str) -> str:
    result = IMPORT_RE.sub(lambda m: f"{m.group(1)}from {PACKAGE}_{m.group(2)} import ", source)
    leftovers = re.findall(rf"^\s*(?:from\s+\.|from\s+{PACKAGE}[\s.]|import\s+{PACKAGE}\b).*$", result, re.M)
    if leftovers:
        raise SystemExit(f"Неподдерживаемые импорты (используйте `from .x import y`): {leftovers}")
    return result


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def collect() -> dict[str, str]:
    files = {"solution.py": flatten((ROOT / "solution.py").read_text(encoding="utf-8"))}
    for module in sorted((ROOT / PACKAGE).glob("*.py")):
        if module.name != "__init__.py":
            files[f"{PACKAGE}_{module.name}"] = flatten(module.read_text(encoding="utf-8"))
    files["requirements.txt"] = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    return files


def smoke_test(files: dict[str, str]) -> None:
    """Импортирует solution в пустом каталоге: ловит забытые модули и вложенные пакеты."""
    with tempfile.TemporaryDirectory() as tmp:
        for name, content in files.items():
            (Path(tmp) / name).write_text(content, encoding="utf-8")
        check = subprocess.run(
            [sys.executable, "solution.py", "--help"], cwd=tmp, capture_output=True, text=True, env={"PATH": ""}
        )
        if check.returncode != 0:
            raise SystemExit(f"solution.py не запускается из плоского архива:\n{check.stderr}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-dirty", action="store_true", help="собрать с незакоммиченными изменениями")
    parser.add_argument("--output", type=Path, help="путь к ZIP (по умолчанию dist/submission-<commit>.zip)")
    args = parser.parse_args()

    dirty = git("status", "--porcelain")
    if dirty and not args.allow_dirty:
        raise SystemExit("Есть незакоммиченные изменения — сабмит собирается только из коммита (см. AGENTS.md).\n" + dirty)
    commit = git("rev-parse", "--short", "HEAD") + ("-dirty" if dirty else "")

    files = collect()
    smoke_test(files)
    output = args.output or ROOT / "dist" / f"submission-{commit}.zip"
    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            info = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))  # воспроизводимый архив
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, content)

    digest = hashlib.sha256(output.read_bytes()).hexdigest()[:16]
    print(f"{output} ({output.stat().st_size // 1024} КБ, sha256 {digest}…), коммит {commit}")
    for name in files:
        print(f"  {name}")


if __name__ == "__main__":
    main()
