"""The offline demo chain on a small dataset (20 days, 300 rows/day): every step must pass."""

from __future__ import annotations

import importlib.util
import logging
import sys
from pathlib import Path
from types import ModuleType

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx2")
pytest.importorskip("fakeredis")

REPO_ROOT = Path(__file__).resolve().parents[2]
DEMO_SCRIPT = REPO_ROOT / "scripts" / "demo.py"
EXPECTED_CHECKS = {
    "data generated",
    "models trained",
    "release gate v2 vs v1",
    "backfill",
    "row counts",
    "idempotent rerun",
    "drift computed",
    "simulated drift flagged",
    "clean days not critical",
    "api answers",
    "cache hit",
    "redis down -> degraded, no 5xx",
}


@pytest.fixture(scope="module")
def demo() -> ModuleType:
    spec = importlib.util.spec_from_file_location("riskplat_demo_script", DEMO_SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # dataclasses look the module up by name
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def smoke_run(demo: ModuleType, tmp_path_factory: pytest.TempPathFactory):
    workdir = tmp_path_factory.mktemp("demo") / "work"
    return demo.run_demo(demo.SMOKE, workdir)


def test_every_step_passes(smoke_run) -> None:
    failed = [f"{c.name}: {c.detail}" for c in smoke_run.checks if not c.ok]
    assert failed == []
    assert {c.name for c in smoke_run.checks} == EXPECTED_CHECKS
    assert smoke_run.ok


def test_summary_ends_with_a_clear_verdict(demo: ModuleType, smoke_run) -> None:
    summary = demo.render_summary(smoke_run)
    assert summary.splitlines()[-1] == "DEMO PASS"
    assert "SIMULATED" in summary  # simulated drift is labelled in the output
    assert "load test: skipped" in summary


def test_the_demo_stays_inside_its_work_folder(smoke_run) -> None:
    root = smoke_run.workdir
    assert (root / "models" / "CURRENT").is_file()
    assert (root / "data" / "warehouse.duckdb").is_file()
    assert (root / "reports" / "releases" / "v2-vs-v1.md").is_file()
    assert (root / "reports" / "drift" / "drift_summary.md").is_file()


def test_the_work_folder_is_only_replaced_when_the_demo_made_it(
    demo: ModuleType, tmp_path: Path
) -> None:
    precious = tmp_path / "precious"
    precious.mkdir()
    (precious / "keep.txt").write_text("data", encoding="utf-8")
    with pytest.raises(SystemExit, match="Refusing"):
        demo.prepare_workdir(precious)
    assert (precious / "keep.txt").is_file()

    own = tmp_path / "own"
    demo.prepare_workdir(own)
    (own / "old.txt").write_text("old", encoding="utf-8")
    demo.prepare_workdir(own)
    assert not (own / "old.txt").exists()


def test_the_demo_ignores_the_environment(
    demo: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("DATA_SOURCE", "real")
    monkeypatch.setenv("WAREHOUSE_BACKEND", "bigquery")
    monkeypatch.setenv("SIMULATE_DRIFT", "false")
    cfg = demo.build_config(tmp_path, demo.SMOKE)
    assert cfg.data_source == "synthetic"
    assert cfg.warehouse_backend == "duckdb"
    assert cfg.drift.simulate is True
    assert cfg.llm_api_key is None
    assert cfg.root == tmp_path


def test_the_redis_log_level_is_restored(demo: ModuleType, smoke_run) -> None:
    assert logging.getLogger("riskplat.serving.redis_io").level == logging.NOTSET
