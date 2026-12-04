"""Backfill: same final state after a rerun, and after a failure in the middle of a run."""

import hashlib
from datetime import date

import pandas as pd
import pytest

from riskplat.batch import backfill, tasks
from riskplat.batch.backfill import date_range, dates_of_test_split, run_backfill
from riskplat.config import Config
from riskplat.warehouse.duckdb_wh import DuckDBWarehouse

# Small world: start_date 2017-12-01, test days 15-19 = 2017-12-16 .. 2017-12-20.
WINDOW = date_range(date(2017, 12, 16), date(2017, 12, 18))  # three days


def fingerprint(cfg: Config, days: list[date]) -> dict[str, object]:
    """Row counts and content checksums of the warehouse tables and the intermediate files."""
    wh = DuckDBWarehouse(cfg.warehouse_path)
    out: dict[str, object] = {}
    for table in ("features_daily", "predictions_daily"):
        frame = wh.read_sql(f"SELECT * FROM {table} ORDER BY score_date, TransactionID")
        digest = hashlib.sha256(pd.util.hash_pandas_object(frame, index=False).values.tobytes())
        out[table] = (len(frame), digest.hexdigest())
    for day in days:
        for path in (tasks.features_path(cfg, day), tasks.predictions_path(cfg, day)):
            out[str(path.relative_to(cfg.root))] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def partitions(cfg: Config) -> pd.DataFrame:
    wh = DuckDBWarehouse(cfg.warehouse_path)
    return wh.read_sql(
        "SELECT score_date, count(*) AS n, count(DISTINCT TransactionID) AS ids "
        "FROM predictions_daily GROUP BY score_date ORDER BY score_date"
    )


def dates_of_test_split_cover_the_test_period(batch_cfg: Config) -> None:
    first, last = dates_of_test_split(batch_cfg)
    assert (first, last) == (date(2017, 12, 16), date(2017, 12, 20))
    assert len(date_range(first, last)) == 5
    with pytest.raises(ValueError, match="before start"):
        date_range(last, first)


def test_running_the_backfill_twice_changes_nothing(batch_cfg: Config) -> None:
    first = run_backfill(WINDOW, batch_cfg, retry_delay_seconds=0)
    assert first.ok
    state_1 = fingerprint(batch_cfg, WINDOW)

    second = run_backfill(WINDOW, batch_cfg, retry_delay_seconds=0)
    assert second.ok
    assert fingerprint(batch_cfg, WINDOW) == state_1


def test_full_test_period_has_one_partition_per_day_without_duplicates(batch_cfg: Config) -> None:
    first, last = dates_of_test_split(batch_cfg)
    days = date_range(first, last)
    assert run_backfill(days, batch_cfg, retry_delay_seconds=0).ok
    assert run_backfill(days, batch_cfg, retry_delay_seconds=0).ok  # a second pass adds nothing
    table = partitions(batch_cfg)
    assert len(table) == len(days) == 5
    assert (table["n"] == table["ids"]).all()  # no duplicate TransactionID within a day
    assert (table["n"] == 300).all()  # the generator makes 300 rows per day


def test_failure_in_the_middle_of_a_run_is_repaired_by_the_retry(
    batch_cfg: Config, tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Day 2 loses its ``publish_to_warehouse`` once: features and predictions files are already
    written, the warehouse has nothing for that day. The retry of the whole chain must end in the
    same state as a run without any failure.
    """
    # Reference: a clean run in its own folder.
    clean_root = tmp_path_factory.mktemp("clean")
    clean = batch_cfg.model_copy(update={"root": clean_root})
    from riskplat.data.synthetic import OUTPUT_FILENAME

    (clean.synthetic_dir).mkdir(parents=True)
    (clean.synthetic_dir / OUTPUT_FILENAME).write_bytes(
        (batch_cfg.synthetic_dir / OUTPUT_FILENAME).read_bytes()
    )
    assert run_backfill(WINDOW, clean, retry_delay_seconds=0).ok

    # The same run with one injected failure.
    real_publish = tasks.publish_to_warehouse
    calls: list[date] = []

    def flaky_publish(score_date, cfg, warehouse=None):
        day = tasks.as_date(score_date)
        calls.append(day)
        if day == WINDOW[1] and calls.count(day) == 1:
            raise RuntimeError("simulated crash before publishing")
        return real_publish(score_date, cfg, warehouse)

    monkeypatch.setattr(tasks, "publish_to_warehouse", flaky_publish)
    result = run_backfill(WINDOW, batch_cfg, retries=1, retry_delay_seconds=0)

    assert result.ok and result.succeeded == WINDOW
    assert calls.count(WINDOW[1]) == 2  # failed once, retried once
    assert len(partitions(batch_cfg)) == len(WINDOW)

    # File checksums are keyed by the path relative to each root, so the two runs compare equal.
    assert fingerprint(batch_cfg, WINDOW) == fingerprint(clean, WINDOW)


def test_a_date_that_keeps_failing_is_reported_and_does_not_stop_the_others(
    batch_cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_predict = tasks.batch_predict

    def broken_predict(score_date, cfg):
        if tasks.as_date(score_date) == WINDOW[1]:
            raise RuntimeError("model unavailable")
        return real_predict(score_date, cfg)

    monkeypatch.setattr(tasks, "batch_predict", broken_predict)
    result = run_backfill(WINDOW, batch_cfg, retries=1, retry_delay_seconds=0)
    assert not result.ok
    assert list(result.failed) == [WINDOW[1]]
    assert "model unavailable" in result.failed[WINDOW[1]]
    assert result.succeeded == [WINDOW[0], WINDOW[2]]

    # Once the problem is gone, running again fills the missing day and leaves the rest alone.
    monkeypatch.setattr(tasks, "batch_predict", real_predict)
    before = partitions(batch_cfg)
    assert run_backfill(WINDOW, batch_cfg, retry_delay_seconds=0).ok
    after = partitions(batch_cfg)
    assert len(before) == 2 and len(after) == 3
    assert (
        after[after["score_date"].isin(before["score_date"])]
        .reset_index(drop=True)
        .equals(before.reset_index(drop=True))
    )


def test_auto_engine_uses_the_cli_loop_when_airflow_is_down(
    batch_cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(backfill, "airflow_is_running", lambda: False)
    assert backfill.choose_engine("auto", batch_cfg) == "cli"
    monkeypatch.setattr(backfill, "airflow_is_running", lambda: True)
    assert backfill.choose_engine("auto", batch_cfg) == "airflow"
    bigquery = batch_cfg.model_copy(update={"warehouse_backend": "bigquery"})
    assert backfill.choose_engine("auto", bigquery) == "cli"
    assert backfill.choose_engine("cli", batch_cfg) == "cli"


def test_main_runs_the_cli_loop_for_a_window(
    batch_cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(backfill, "load_config", lambda: batch_cfg)
    monkeypatch.setattr(backfill, "airflow_is_running", lambda: False)
    args = ["--start", "2017-12-16", "--end", "2017-12-17"]
    assert backfill.main(args) == 0
    assert len(partitions(batch_cfg)) == 2
    assert backfill.main(["--start", "2030-01-01", "--end", "2030-01-02", "--retries", "0"]) == 1


def test_airflow_check_is_false_when_docker_is_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_docker(*args: object, **kwargs: object) -> None:
        raise FileNotFoundError("docker")

    monkeypatch.setattr(backfill.subprocess, "run", no_docker)
    assert backfill.airflow_is_running() is False
