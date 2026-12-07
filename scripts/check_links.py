"""Check relative links in the repository's Markdown files. Offline: web links are not fetched.

    python scripts/check_links.py [FILE_OR_FOLDER ...]      # default: the repository's docs

A link is broken when its target file or folder does not exist, or when it points to a heading
(`file.md#heading`) that the target Markdown file does not have. Links inside code fences and
inline code are ignored. Exit code 1 if any link is broken.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Iterable
from pathlib import Path
from urllib.parse import unquote

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TARGETS = ("README.md", "docs")
EXTERNAL = ("http://", "https://", "mailto:", "ftp://")

LINK = re.compile(r"(?<!!)\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
IMAGE = re.compile(r"!\[[^\]]*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
INLINE_CODE = re.compile(r"`[^`\n]*`")
HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")
FENCE = re.compile(r"^\s{0,3}(```|~~~)")


def slugify(heading: str) -> str:
    """GitHub's anchor for a heading: lower case, punctuation removed, spaces become hyphens."""
    text = re.sub(r"[`*_]", "", heading.strip().lower())
    text = re.sub(r"[^\w\- ]", "", text)
    return text.replace(" ", "-")


def prose_lines(text: str) -> Iterable[tuple[int, str]]:
    """(line number, line) outside code fences, with inline code blanked out."""
    fence: str | None = None
    for number, line in enumerate(text.splitlines(), start=1):
        match = FENCE.match(line)
        if match:
            marker = match.group(1)
            fence = None if fence == marker else (fence or marker)
            continue
        if fence is None:
            yield number, INLINE_CODE.sub("", line)


def anchors_of(path: Path, cache: dict[Path, set[str]]) -> set[str]:
    if path not in cache:
        found: set[str] = set()
        seen: dict[str, int] = {}
        for _, line in prose_lines(path.read_text(encoding="utf-8")):
            match = HEADING.match(line)
            if match:
                slug = slugify(match.group(1))
                count = seen.get(slug, 0)
                seen[slug] = count + 1
                found.add(slug if count == 0 else f"{slug}-{count}")
        cache[path] = found
    return cache[path]


def check_file(path: Path, cache: dict[Path, set[str]]) -> list[str]:
    """Problems found in one Markdown file, as ``path:line: message``."""
    problems: list[str] = []
    text = path.read_text(encoding="utf-8")
    for number, line in prose_lines(text):
        for target in [*LINK.findall(line), *IMAGE.findall(line)]:
            if target.startswith(EXTERNAL):
                continue
            where = f"{_shown(path)}:{number}"
            file_part, _, anchor = unquote(target).partition("#")
            if not file_part:
                resolved = path
            else:
                resolved = (path.parent / file_part).resolve()
                if not resolved.exists():
                    problems.append(f"{where}: missing target {target}")
                    continue
            if anchor and resolved.is_file() and resolved.suffix.lower() == ".md":
                if anchor.lower() not in anchors_of(resolved, cache):
                    problems.append(f"{where}: no heading '#{anchor}' in {_shown(resolved)}")
    return problems


def _shown(path: Path) -> str:
    try:
        return path.resolve().relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def markdown_files(targets: Iterable[Path]) -> list[Path]:
    files: list[Path] = []
    for target in targets:
        if target.is_dir():
            files.extend(sorted(target.rglob("*.md")))
        elif target.is_file():
            files.append(target)
    return files


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Check relative links in Markdown files.")
    parser.add_argument("paths", nargs="*", type=Path, help="files or folders to check")
    args = parser.parse_args(argv)
    targets = args.paths or [REPO_ROOT / name for name in DEFAULT_TARGETS]
    files = markdown_files(targets)
    cache: dict[Path, set[str]] = {}
    problems = [problem for file in files for problem in check_file(file, cache)]
    for problem in problems:
        print(problem, file=sys.stderr)
    print(f"checked {len(files)} Markdown files, {len(problems)} broken links")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
