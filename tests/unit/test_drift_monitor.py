"""Daily drift monitor: rows, idempotency, labels, and the errors it must not hide."""

import json
from datetime import date

import pandas as pd
import pytest

from riskplat.batch import run as batch_run
from riskplat.batch import tasks
from riskplat.config import Config
from riskplat.drift import monitor, psi
from riskplat.warehouse.duckdb_wh import DuckDBWarehouse

# Small world: start_date 2017-12-01, test days 15-19 = 2017-12-16 .. 2017-12-20.
DAYS = [date(2017, 12, 16), date(2017, 12, 17), date(2017, 12, 18)]
EXPECTED_FEATURES = {*psi.MONITORED_FEATURES, psi.SCORE_FEATURE}


@pytest.fixture
def cfg(batch_cfg: Config) -> Config:
    return batch_cfg


@pytest.fixture
def scored(cfg: Config) -> Config:
    for day in DAYS:
        batch_run.run_date(day, cfg)
    return cfg


def table(cfg: Config) -> pd.DataFrame:
    return monitor.read_drift(DuckDBWarehouse(cfg.warehouse_path))


def test_one_row_per_monitored_feature_and_the_score(scored: Config) -> None:
    rows = monitor.run(DAYS[0], scored)
    assert set(rows["feature"]) == EXPECTED_FEATURES
    assert len(rows) == 8
    assert rows["psi"].map(lambda v: v >= 0 and v < float("inf")).all()
    assert set(rows["status"]) <= {"ok", "warn", "critical"}
    assert list(rows.columns) == ["score_date", "feature", "psi", "status", "simulated"]
    stored = table(scored)
    assert len(stored) == 8
    assert (stored["score_date"] == DAYS[0]).all()


def test_status_matches_the_configured_thresholds(scored: Config) -> None:
    rows = monitor.run(DAYS[0], scored)
    for row in rows.itertuples():
        assert row.status == psi.status_for(row.psi, scored.drift)


def test_rerunning_a_date_does_not_duplicate_rows(scored: Config) -> None:
    monitor.run(DAYS[0], scored)
    first = table(scored)
    monitor.run(DAYS[0], scored)
    monitor.run(DAYS[0], scored)
    second = table(scored)
    assert len(second) == 8
    pd.testing.assert_frame_equal(first, second)


def test_the_drift_file_is_identical_after_a_rerun(scored: Config) -> None:
    path = monitor.compute_psi(DAYS[0], scored)
    before = path.read_bytes()
    assert monitor.compute_psi(DAYS[0], scored) == path
    assert path.read_bytes() == before


def test_clean_days_have_no_critical_status(scored: Config) -> None:
    failed = monitor.run_all(scored)
    assert failed == {}
    stored = table(scored)
    assert set(stored["score_date"]) == set(DAYS)
    assert len(stored) == 8 * len(DAYS)
    assert "critical" not in set(stored["status"])
    assert not stored["simulated"].any()


def test_scored_dates_lists_only_dates_with_both_files(scored: Config) -> None:
    tasks.predictions_path(scored, DAYS[2]).unlink()
    assert monitor.scored_dates(scored) == DAYS[:2]
    assert monitor.scored_dates(scored.model_copy(update={"root": scored.root / "none"})) == []


def test_simulated_label_comes_from_the_batch_marker(scored: Config) -> None:
    tasks.simulation_path(scored, DAYS[1]).write_text(
        json.dumps({"simulated": True}), encoding="utf-8"
    )
    monitor.run_all(scored)
    stored = table(scored)
    flagged = stored.groupby("score_date")["simulated"].all()
    assert flagged.to_dict() == {DAYS[0]: False, DAYS[1]: True, DAYS[2]: False}


def test_failed_date_does_not_stop_the_others(scored: Config) -> None:
    tasks.features_path(scored, DAYS[1]).unlink()
    failed = monitor.run_all(scored, DAYS)
    assert list(failed) == [DAYS[1]]
    assert set(table(scored)["score_date"]) == {DAYS[0], DAYS[2]}


def test_missing_batch_output_gives_a_clear_error(cfg: Config) -> None:
    with pytest.raises(monitor.DriftError, match="build_features"):
        monitor.compute_psi(DAYS[0], cfg)
    with pytest.raises(monitor.DriftError, match="compute_psi"):
        monitor.publish_drift(DAYS[0], cfg)


def test_predictions_from_another_model_are_refused(scored: Config) -> None:
    path = tasks.predictions_path(scored, DAYS[0])
    preds = pd.read_parquet(path)
    preds["model_version"] = "v2"
    preds.to_parquet(path, index=False)
    with pytest.raises(monitor.DriftError, match=r"CURRENT is v1"):
        monitor.compute_psi(DAYS[0], scored)


def test_reference_from_other_data_source_is_refused(scored: Config) -> None:
    real = scored.model_copy(update={"data_source": "real"})
    with pytest.raises(monitor.DriftError, match="DATA_SOURCE"):
        monitor.compute_psi(DAYS[0], real)


def test_mismatched_row_counts_are_refused(scored: Config) -> None:
    path = tasks.predictions_path(scored, DAYS[0])
    pd.read_parquet(path).iloc[:-1].to_parquet(path, index=False)
    with pytest.raises(monitor.DriftError, match="predictions"):
        monitor.compute_psi(DAYS[0], scored)


def test_report_has_one_row_per_date_and_no_simulated_notice_when_clean(scored: Config) -> None:
    monitor.run_all(scored)
    path = monitor.write_report(scored)
    text = path.read_text(encoding="utf-8")
    assert path == scored.reports_dir / "drift" / "drift_summary.md"
    for day in DAYS:
        assert f"| {day} |" in text
    assert "SIMULATED DRIFT" not in text


def test_report_carries_the_simulated_label(scored: Config) -> None:
    tasks.simulation_path(scored, DAYS[0]).write_text(
        json.dumps({"simulated": True}), encoding="utf-8"
    )
    monitor.run_all(scored)
    text = monitor.write_report(scored).read_text(encoding="utf-8")
    assert "SIMULATED DRIFT" in text
    assert f"| {DAYS[0]} | SIMULATED |" in text
    assert f"| {DAYS[1]} | no |" in text


def test_cli_runs_every_scored_date_and_fails_without_any(scored: Config, monkeypatch) -> None:
    monkeypatch.setattr(monitor, "load_config", lambda: scored)
    assert monitor.main([]) == 0
    assert set(table(scored)["score_date"]) == set(DAYS)
    assert monitor.main(["--date", DAYS[0].isoformat()]) == 0
    assert len(table(scored)) == 8 * len(DAYS)
    empty = scored.model_copy(update={"root": scored.root / "none"})
    monkeypatch.setattr(monitor, "load_config", lambda: empty)
    assert monitor.main([]) == 1
