"""scripts/check_repo.py flags large files, data files and credentials, and nothing harmless."""

from __future__ import annotations

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_repo.py"


@pytest.fixture(scope="module")
def repo_check() -> ModuleType:
    spec = importlib.util.spec_from_file_location("riskplat_check_repo", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write(root: Path, name: str, text: str | bytes) -> str:
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(text, bytes):
        path.write_bytes(text)
    else:
        path.write_text(text, encoding="utf-8")
    return name


# Built from pieces so this test file does not contain a credential pattern itself.
KEY_NAME = "LLM_API" + "_KEY"
PRIVATE_FIELD = '"private' + '_key": "abc"'
TOKEN = "sk" + "-" + "a1b2c3d4e5f6g7h8i9j0k1l2"


def test_harmless_files_pass(repo_check: ModuleType, tmp_path: Path) -> None:
    names = [
        write(tmp_path, ".env.example", f"{KEY_NAME}=\nLLM_BASE_URL=https://example.com\n"),
        write(tmp_path, "src/code.py", "api_key = load()\nprint('sk-short')\n"),
        write(tmp_path, "data/raw/.gitkeep", ""),
        write(tmp_path, "docs/note.md", f"Set `{KEY_NAME}=<your key>` in .env.\n"),
        write(tmp_path, "logo.png", b"\x89PNG\x00\xff" * 10),
    ]
    assert repo_check.check_files(tmp_path, names) == []


@pytest.mark.parametrize(
    ("name", "content", "expected"),
    [
        ("notes.txt", f"{KEY_NAME}=abcdef123456\n", "API key value"),
        ("notes.txt", f"export {KEY_NAME}: 'abcdef123456'\n", "API key value"),
        ("key.json", "{" + PRIVATE_FIELD + "}", "GCP key file field"),
        ("a.pem", "-----BEGIN RSA PRIVATE" + " KEY-----\n", "private key block"),
        ("a.txt", f"token {TOKEN}\n", "looks like an API key"),
        (".env", "X=1\n", "must not be in git"),
        ("data/synthetic/x.csv", "a,b\n", "must not be in git"),
        ("models/v1/model.joblib", b"\x00\x01", "must not be in git"),
        ("w.duckdb", b"\x00", "must not be in git"),
    ],
)
def test_problems_are_reported(
    repo_check: ModuleType, tmp_path: Path, name: str, content: str | bytes, expected: str
) -> None:
    write(tmp_path, name, content)
    problems = repo_check.check_files(tmp_path, [name])
    assert problems, name
    assert expected in " ".join(problems)


def test_a_file_over_one_megabyte_is_reported(repo_check: ModuleType, tmp_path: Path) -> None:
    name = write(tmp_path, "big.bin", b"\x00" * (repo_check.MAX_BYTES + 1))
    assert "larger than" in " ".join(repo_check.check_files(tmp_path, [name]))


def test_candidates_are_tracked_plus_unignored_untracked_files(
    repo_check: ModuleType, tmp_path: Path
) -> None:
    def git(*args: str) -> None:
        subprocess.run(["git", *args], cwd=tmp_path, check=True, capture_output=True)

    git("init", "-q")
    write(tmp_path, ".gitignore", "ignored/\n")
    write(tmp_path, "tracked.txt", "a")
    write(tmp_path, "ignored/secret.txt", "b")
    git("add", "tracked.txt")
    write(tmp_path, "new.txt", "c")
    names = repo_check.candidate_files(tmp_path)
    assert names == [".gitignore", "new.txt", "tracked.txt"]


def test_this_repository_is_clean(repo_check: ModuleType) -> None:
    root = repo_check.REPO_ROOT
    names = repo_check.candidate_files(root)
    assert repo_check.check_files(root, names) == []
