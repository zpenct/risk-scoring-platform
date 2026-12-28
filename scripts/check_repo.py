"""Repository hygiene check: no large files, no data or secrets in git.

    python scripts/check_repo.py

Looks at every file git tracks and every file that is not tracked yet but also not ignored
(what the next `git add .` would pick up). Fails when it finds

* a file larger than 1 MB,
* a file that must never be committed (`.env`, files under `data/`, model binaries, DuckDB files,
  Kaggle or GCP key files),
* a credential pattern: a private key block, a `"private_key"` field of a GCP key file, an
  `*_API_KEY=` setting with a value, or a token that looks like `sk-...`.

Empty settings such as `LLM_API_KEY=` in `.env.example` are fine.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
MAX_BYTES = 1_000_000  # 1 MB

# Paths that must not be in git. `data/` may only hold placeholder files.
FORBIDDEN_PATHS = (
    (re.compile(r"(^|/)\.env$"), "an .env file holds secrets"),
    (re.compile(r"^data/(?!.*\.gitkeep$).+"), "data/ is git-ignored (generate or download it)"),
    (re.compile(r"\.(duckdb|joblib|parquet)$"), "data and model binaries are git-ignored"),
    (re.compile(r"(^|/)kaggle\.json$"), "a Kaggle token"),
    (re.compile(r"(^|/)secrets/"), "the secrets folder"),
)

# The patterns are written in pieces so that this file does not match itself.
_KEY_NAMES = "|".join(
    f"{vendor}_API" + "_KEY" for vendor in ("ANTHROPIC", "LLM", "DEEPSEEK", "OPENAI")
)
CREDENTIAL_PATTERNS = (
    (re.compile('"private' + '_key"\\s*:'), "GCP key file field"),
    (re.compile("-----BEGIN [A-Z ]*PRIVATE" + " KEY-----"), "private key block"),
    (re.compile(f"\\b(?:{_KEY_NAMES})\\s*[=:]\\s*[\"']?[A-Za-z0-9._\\-]{{8,}}"), "API key value"),
    (re.compile("\\bsk" + "-[A-Za-z0-9_\\-]{20,}"), "token that looks like an API key"),
    (re.compile("\\bhf" + "_[A-Za-z0-9]{30,}"), "Hugging Face token"),
    (re.compile("\\bHF_" + "TOKEN\\s*[=:]\\s*[\"']?[A-Za-z0-9_]{8,}"), "Hugging Face token value"),
)


def candidate_files(root: Path) -> list[str]:
    """Tracked files plus untracked files that are not ignored, relative to ``root``."""
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=root,
        capture_output=True,
        check=True,
    )
    names = {name for name in result.stdout.decode("utf-8").split("\0") if name}
    return sorted(name for name in names if (root / name).is_file())


def check_files(root: Path, names: Iterable[str]) -> list[str]:
    """Problems found in ``names`` (paths relative to ``root``)."""
    problems: list[str] = []
    for name in names:
        path = root / name
        for pattern, reason in FORBIDDEN_PATHS:
            if pattern.search(name):
                problems.append(f"{name}: must not be in git ({reason})")
        size = path.stat().st_size
        if size > MAX_BYTES:
            problems.append(f"{name}: {size:,} bytes is larger than {MAX_BYTES:,}")
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue  # binary file: only its path and size are checked
        for number, line in enumerate(text.splitlines(), start=1):
            for pattern, reason in CREDENTIAL_PATTERNS:
                if pattern.search(line):
                    problems.append(f"{name}:{number}: looks like a credential ({reason})")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check for large files, data and secrets in git.")
    parser.add_argument("--root", type=Path, default=REPO_ROOT, help="repository root")
    args = parser.parse_args(argv)
    names = candidate_files(args.root)
    problems = check_files(args.root, names)
    for problem in problems:
        print(problem, file=sys.stderr)
    print(f"checked {len(names)} files, {len(problems)} problems")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
