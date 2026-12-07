"""scripts/check_links.py finds missing files and missing headings, and nothing else."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_links.py"


@pytest.fixture(scope="module")
def links() -> ModuleType:
    spec = importlib.util.spec_from_file_location("riskplat_check_links", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def test_valid_links_pass(links: ModuleType, tmp_path: Path) -> None:
    write(tmp_path / "docs" / "other.md", "# Other\n\n## Second heading!\n")
    write(tmp_path / "img" / "a.png", "x")
    page = write(
        tmp_path / "docs" / "page.md",
        "[a](other.md) [b](other.md#second-heading) [c](#top) [d](https://example.com/x)\n"
        "![i](../img/a.png) [e](../docs)\n\n# Top\n",
    )
    assert links.check_file(page, {}) == []


def test_missing_file_and_heading_are_reported_with_line_numbers(
    links: ModuleType, tmp_path: Path
) -> None:
    write(tmp_path / "other.md", "# Other\n")
    page = write(
        tmp_path / "page.md",
        "intro\n[gone](nope.md)\n[bad anchor](other.md#nothing)\n[bad local](#missing)\n",
    )
    problems = links.check_file(page, {})
    assert len(problems) == 3
    assert "page.md:2: missing target nope.md" in problems[0]
    assert "page.md:3: no heading '#nothing'" in problems[1]
    assert "page.md:4: no heading '#missing'" in problems[2]


def test_code_is_not_checked(links: ModuleType, tmp_path: Path) -> None:
    page = write(
        tmp_path / "page.md",
        "Use `[x](missing.md)` in text.\n\n```text\n[y](also-missing.md)\n```\n",
    )
    assert links.check_file(page, {}) == []


def test_main_exit_code(links: ModuleType, tmp_path: Path) -> None:
    good = write(tmp_path / "good.md", "[self](good.md)\n")
    bad = write(tmp_path / "bad.md", "[x](nowhere.md)\n")
    assert links.main([str(good)]) == 0
    assert links.main([str(bad)]) == 1
