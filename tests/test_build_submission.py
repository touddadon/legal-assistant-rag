import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_submission", ROOT / "scripts" / "build_submission.py")
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


def test_flatten_rewrites_relative_and_package_imports():
    source = "from .kb import KBDocument\nfrom legal_rag.config import Settings\n    from .llm import X\n"
    assert build.flatten(source) == (
        "from legal_rag_kb import KBDocument\nfrom legal_rag_config import Settings\n    from legal_rag_llm import X\n"
    )


def test_flatten_rejects_unsupported_imports():
    with pytest.raises(SystemExit):
        build.flatten("import legal_rag.kb\n")
    with pytest.raises(SystemExit):
        build.flatten("from . import kb\n")


def test_flat_archive_runs():
    files = build.collect()
    assert "solution.py" in files and "requirements.txt" in files
    assert all("/" not in name for name in files)
    build.smoke_test(files)


def test_prototype_archive_refuses_secrets_and_data():
    import importlib.util
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "scripts" / "build_prototype.py"
    spec = importlib.util.spec_from_file_location("build_prototype", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    assert module.forbidden(".env") and module.forbidden("knowledge-base/a.txt") and module.forbidden("data/legal.db")
    assert not module.forbidden(".env.example") and not module.forbidden("app/main.py")
