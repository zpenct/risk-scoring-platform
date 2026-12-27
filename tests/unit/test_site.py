"""Static results page: built offline from the same sources as the dashboard."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import pytest

from riskplat.config import Config

pytest.importorskip("markdown")
pytest.importorskip("matplotlib")

from riskplat.ui import site  # noqa: E402


def _checksums(cfg: Config) -> dict[str, str]:
    files = [cfg.warehouse_path, *sorted(p for p in cfg.models_dir.rglob("*") if p.is_file())]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


@pytest.fixture(scope="module")
def page(scored_world: Config, tmp_path_factory: pytest.TempPathFactory) -> str:
    out = tmp_path_factory.mktemp("site") / "index.html"
    site.build(scored_world, out, repo_url="https://github.com/example/repo")
    return out.read_text(encoding="utf-8")


def test_the_page_has_every_section_and_labels_its_data(page: str) -> None:
    for anchor in ("architecture", "models", "batch", "drift", "serving", "agent"):
        assert f'id="{anchor}"' in page
    assert "synthetic data" in page
    assert "simulated drift" in page.lower()
    assert "https://github.com/example/repo" in page


def test_charts_are_inline_and_nothing_is_loaded_from_the_network(page: str) -> None:
    assert page.count("<svg") == 3  # PR-AUC, daily volume, drift heatmap
    assert not re.search(r"<script[^>]+src=|<link[^>]+href=|<img[^>]+src=['\"]http", page)


def test_numbers_come_from_the_warehouse_and_models(scored_world: Config, page: str) -> None:
    from riskplat.ui import data

    tools = data.open_tools(scored_world)
    overview = data.overview(scored_world, tools)
    assert f"{overview.rows_scored:,}" in page
    models = data.model_table(tools, overview.model_versions)
    test = models[models["split"] == "test"].set_index("version")
    assert f"{test.loc['v2', 'pr_auc']:.3f} vs {test.loc['v1', 'pr_auc']:.3f}" in page


def test_no_local_paths_leak_into_the_page(scored_world: Config, page: str) -> None:
    assert str(scored_world.root) not in page
    assert not re.search(r"[A-Za-z]:\\\\|[A-Za-z]:\\[A-Za-z]|/home/|/Users/", page)


def test_two_builds_differ_only_in_the_build_time(scored_world: Config, tmp_path: Path) -> None:
    first, second = tmp_path / "a.html", tmp_path / "b.html"
    site.build(scored_world, first)
    site.build(scored_world, second)
    stamp = re.compile(r"Built \d{4}-\d{2}-\d{2} \d{2}:\d{2} UTC")
    a = stamp.sub("", first.read_text(encoding="utf-8"))
    b = stamp.sub("", second.read_text(encoding="utf-8"))
    assert a == b


def test_building_the_page_changes_nothing(scored_world: Config, tmp_path: Path) -> None:
    before = _checksums(scored_world)
    site.build(scored_world, tmp_path / "index.html")
    assert _checksums(scored_world) == before


def test_repo_url_from_git_remotes() -> None:
    assert site.repo_web_url("https://github.com/o/r.git") == "https://github.com/o/r"
    assert site.repo_web_url("git@github.com:o/r.git") == "https://github.com/o/r"
    assert site.repo_web_url("https://gitlab.com/o/r.git") is None
    assert site.repo_web_url(None) is None
