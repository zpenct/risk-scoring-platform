"""The four MCP tools as plain functions: correct data, structured errors, strictly read-only.

World: the 20-day synthetic data of ``small_world`` scored with v1 over the test days
2017-12-16 .. 2017-12-20, drift computed, and simulated drift on the last two days.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
from tests.conftest import SmallWorld, small_config

from riskplat.batch import tasks
from riskplat.batch.backfill import date_range, run_backfill
from riskplat.config import Config
from riskplat.data.synthetic import OUTPUT_FILENAME, write_parquet
from riskplat.drift import monitor
from riskplat.mcp_server.tools import MAX_TOP_N, TOOL_NAMES, AnalystTools, is_error
from riskplat.models.registry import read_metadata
from riskplat.serving.schemas import ScoreRequest, payload_from_row
from riskplat.serving.scorer import Scorer
from riskplat.warehouse import WarehouseError
from riskplat.warehouse.duckdb_wh import DuckDBWarehouse

TEST_DAYS = date_range(date(2017, 12, 16), date(2017, 12, 20))
CLEAN_DAY = "2017-12-16"
SIMULATED_DAY = "2017-12-20"


@pytest.fixture(scope="module")
def world(small_world: SmallWorld, tmp_path_factory: pytest.TempPathFactory) -> Config:
    root = tmp_path_factory.mktemp("mcp_world")
    paths = small_world.cfg.paths.model_copy(update={"models": str(small_world.models_dir)})
    drift = small_world.cfg.drift.model_copy(update={"simulate": True, "simulate_last_days": 2})
    cfg = small_world.cfg.model_copy(update={"root": root, "paths": paths, "drift": drift})
    write_parquet(small_world.raw, cfg.synthetic_dir / OUTPUT_FILENAME)
    assert run_backfill(TEST_DAYS, cfg, retry_delay_seconds=0).ok
    assert monitor.run_all(cfg) == {}
    return cfg


@pytest.fixture
def tools(world: Config) -> AnalystTools:
    return AnalystTools(world)


def fingerprint(*folders: Path) -> dict[str, str]:
    """SHA-256 of every file under the folders (relative path -> digest)."""
    found = {}
    for folder in folders:
        for path in sorted(p for p in folder.rglob("*") if p.is_file()):
            found[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return found


def assert_clean_error(result: dict[str, Any], code: str) -> dict[str, Any]:
    assert is_error(result), result
    assert result["error"]["code"] == code, result
    assert "Traceback" not in json.dumps(result)
    return result["error"]


# ----- list_risky_transactions


def test_risky_transactions_are_the_top_scores_of_that_day(
    tools: AnalystTools, world: Config
) -> None:
    result = tools.list_risky_transactions(CLEAN_DAY, 5)
    assert not is_error(result)
    stored = pd.read_parquet(tasks.predictions_path(world, CLEAN_DAY))
    expected = stored.sort_values(["score", "TransactionID"], ascending=[False, True]).head(5)
    assert [t["transaction_id"] for t in result["transactions"]] == list(expected["TransactionID"])
    scores = [t["score"] for t in result["transactions"]]
    assert scores == sorted(scores, reverse=True)
    assert result["date"] == CLEAN_DAY
    assert result["total_scored"] == len(stored)
    assert result["total_blocked"] == int((stored["decision"] == "block").sum())
    assert {t["model_version"] for t in result["transactions"]} == {"v1"}


def test_default_top_n_is_ten(tools: AnalystTools) -> None:
    assert len(tools.list_risky_transactions(CLEAN_DAY)["transactions"]) == 10


def test_top_n_is_capped_at_100(tools: AnalystTools) -> None:
    result = tools.list_risky_transactions(CLEAN_DAY, 1000)
    assert result["top_n_requested"] == 1000
    assert result["top_n_applied"] == MAX_TOP_N
    assert len(result["transactions"]) == MAX_TOP_N
    assert "capped" in result["note"]


@pytest.mark.parametrize("bad", [0, -3, "x", 2.5, True, None])
def test_invalid_top_n_is_a_structured_error(tools: AnalystTools, bad: Any) -> None:
    assert_clean_error(tools.list_risky_transactions(CLEAN_DAY, bad), "invalid_top_n")


@pytest.mark.parametrize("bad", ["2017-13-01", "yesterday", "", "2017/12/16", 20171216, None])
def test_invalid_date_is_a_structured_error(tools: AnalystTools, bad: Any) -> None:
    assert_clean_error(tools.list_risky_transactions(bad), "invalid_date")
    if bad is not None:  # for get_drift_summary None means "the latest day"
        assert_clean_error(tools.get_drift_summary(bad), "invalid_date")


def test_unknown_date_reports_the_available_range(tools: AnalystTools) -> None:
    error = assert_clean_error(tools.list_risky_transactions("2019-01-01"), "no_data")
    assert (error["first_date"], error["last_date"]) == ("2017-12-16", "2017-12-20")
    assert "2017-12-16 to 2017-12-20" in error["message"]


# ----- get_drift_summary


def test_drift_summary_defaults_to_the_latest_day(tools: AnalystTools) -> None:
    result = tools.get_drift_summary()
    assert result["date"] == SIMULATED_DAY
    assert result["latest_date_used"] is True


def test_drift_summary_matches_drift_daily_and_flags_simulation(
    tools: AnalystTools, world: Config
) -> None:
    result = tools.get_drift_summary(SIMULATED_DAY)
    stored = monitor.read_drift(DuckDBWarehouse(world.warehouse_path))
    day = stored[stored["score_date"] == date.fromisoformat(SIMULATED_DAY)]
    assert {f["feature"]: f["status"] for f in result["features"]} == dict(
        zip(day["feature"], day["status"], strict=True)
    )
    for row in result["features"]:
        expected_psi = float(day.set_index("feature").loc[row["feature"], "psi"])
        assert row["psi"] == pytest.approx(expected_psi, abs=1e-6)
    psis = [f["psi"] for f in result["features"]]
    assert psis == sorted(psis, reverse=True)
    assert sum(result["counts"].values()) == len(day) == 8
    assert result["counts"]["critical"] >= 1
    assert result["worst_status"] == "critical"
    assert result["simulated"] is True
    assert "SIMULATED" in result["note"]
    assert result["thresholds"] == {"warn": 0.1, "critical": 0.25}


def test_drift_summary_of_a_clean_day_is_not_simulated(tools: AnalystTools) -> None:
    result = tools.get_drift_summary(CLEAN_DAY)
    assert result["simulated"] is False
    assert "note" not in result
    assert result["counts"]["critical"] == 0
    assert result["latest_date_used"] is False


def test_drift_summary_of_an_unknown_day(tools: AnalystTools) -> None:
    error = assert_clean_error(tools.get_drift_summary("2017-01-01"), "no_data")
    assert error["last_date"] == SIMULATED_DAY


# ----- get_model_metrics


def test_metrics_default_to_the_current_model(tools: AnalystTools, world: Config) -> None:
    result = tools.get_model_metrics()
    meta = read_metadata("v1", world.models_dir)
    assert result["version"] == "v1" and result["is_current"] is True
    assert result["metrics"] == meta["metrics"]
    assert result["threshold"] == meta["threshold"]
    assert result["cost_ratio"] == meta["cost_ratio"]
    assert result["data_source"] == "synthetic"
    assert result["available_versions"] == ["v1", "v2"]
    assert result["split_ranges"]["train"]["days"] == list(meta["train_days"])
    assert result["split_ranges"]["train"]["dates"] == ["2017-12-01", "2017-12-10"]
    assert result["split_ranges"]["test"]["dates"] == ["2017-12-16", "2017-12-20"]
    assert set(result["metrics"]) == {"train", "val", "test"}


def test_metrics_of_a_named_version(tools: AnalystTools, world: Config) -> None:
    result = tools.get_model_metrics("v2")
    assert result["version"] == "v2" and result["is_current"] is False
    assert result["model_type"] == "lightgbm"
    assert result["metrics"]["test"] == read_metadata("v2", world.models_dir)["metrics"]["test"]


@pytest.mark.parametrize("bad", ["v9", "latest", "../v1", "", 7])
def test_unknown_model_lists_the_available_versions(tools: AnalystTools, bad: Any) -> None:
    error = assert_clean_error(tools.get_model_metrics(bad), "unknown_model")
    assert error["available_versions"] == ["v1", "v2"]


# ----- score_transaction


def test_score_matches_the_scorer_without_history(
    tools: AnalystTools, world: Config, small_world: SmallWorld
) -> None:
    payload = payload_from_row(small_world.raw.iloc[100])
    result = tools.score_transaction(payload)
    expected = Scorer.load(world).score(ScoreRequest.model_validate(payload), {})
    assert result["score"] == pytest.approx(expected.score, abs=1e-12)
    assert result["decision"] == expected.decision
    assert result["model_version"] == "v1"
    assert result["transaction_id"] == payload["transaction_id"]
    assert result["history_used"] is False
    assert "history" in result["note"]
    assert 0.0 <= result["score"] <= 1.0
    json.dumps(result)  # JSON-serializable


def test_invalid_transaction_names_the_problem_fields(
    tools: AnalystTools, small_world: SmallWorld
) -> None:
    payload = payload_from_row(small_world.raw.iloc[100])
    broken = {k: v for k, v in payload.items() if k != "transaction_amt"}
    broken["transaction_dt"] = -5
    broken["surprise"] = 1
    error = assert_clean_error(tools.score_transaction(broken), "invalid_transaction")
    fields = {p["field"] for p in error["problems"]}
    assert {"transaction_amt", "transaction_dt", "surprise"} <= fields
    assert all(set(p) == {"field", "problem"} for p in error["problems"])  # no input values


@pytest.mark.parametrize("bad", ["text", 5, None, [1, 2]])
def test_transaction_must_be_an_object(tools: AnalystTools, bad: Any) -> None:
    assert_clean_error(tools.score_transaction(bad), "invalid_transaction")


# ----- failures of the environment


def test_missing_warehouse_and_models_are_errors_and_create_nothing(
    tmp_path: Path, small_world: SmallWorld
) -> None:
    empty = AnalystTools(small_config(tmp_path))
    assert_clean_error(empty.list_risky_transactions(CLEAN_DAY), "warehouse_unavailable")
    assert_clean_error(empty.get_drift_summary(), "warehouse_unavailable")
    assert_clean_error(empty.get_model_metrics(), "no_current_model")
    valid = payload_from_row(small_world.raw.iloc[0])
    assert_clean_error(empty.score_transaction(valid), "model_unavailable")
    assert list(tmp_path.iterdir()) == []


def test_unexpected_exception_is_hidden_from_the_caller(tools: AnalystTools) -> None:
    def boom(*_: Any, **__: Any) -> Any:
        raise RuntimeError("secret internal detail")

    tools._query = boom  # type: ignore[method-assign]
    error = assert_clean_error(tools.get_drift_summary(CLEAN_DAY), "internal_error")
    assert "secret internal detail" not in json.dumps(error)


# ----- read-only guarantee


def test_running_every_tool_changes_no_file(
    tools: AnalystTools, world: Config, small_world: SmallWorld
) -> None:
    folders = (world.root, small_world.models_dir)
    before = fingerprint(*folders)
    assert any(path.endswith("warehouse.duckdb") for path in before)
    payload = payload_from_row(small_world.raw.iloc[7])
    calls = [
        lambda: tools.score_transaction(payload),
        lambda: tools.score_transaction({"transaction_id": 1}),
        lambda: tools.get_model_metrics(),
        lambda: tools.get_model_metrics("v2"),
        lambda: tools.get_model_metrics("v9"),
        lambda: tools.get_drift_summary(),
        lambda: tools.get_drift_summary(CLEAN_DAY),
        lambda: tools.get_drift_summary("2001-01-01"),
        lambda: tools.list_risky_transactions(CLEAN_DAY, 50),
        lambda: tools.list_risky_transactions("2001-01-01"),
    ]
    for call in calls:
        call()
    assert fingerprint(*folders) == before


def test_the_warehouse_handle_cannot_write(tools: AnalystTools) -> None:
    frame = pd.DataFrame({"score_date": [date(2017, 12, 16)]})
    with pytest.raises(WarehouseError, match="read-only"):
        tools.warehouse.write_partition("drift_daily", date(2017, 12, 16), frame)


def test_tools_module_does_not_import_mcp() -> None:
    code = (
        "import sys, riskplat.mcp_server.tools; "
        "print(any(m == 'mcp' or m.startswith('mcp.') for m in sys.modules))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    ).stdout.strip()
    assert out == "False"


# ----- the server registers exactly these tools


def test_server_lists_exactly_the_four_read_only_tools(tools: AnalystTools) -> None:
    pytest.importorskip("mcp")
    from riskplat.mcp_server.server import build_server

    listed = asyncio.run(build_server(tools=tools).list_tools())
    assert sorted(t.name for t in listed) == sorted(TOOL_NAMES)
    assert len(listed) == 4
    for tool in listed:
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.destructive_hint is False
        assert tool.description and len(tool.description) > 40
