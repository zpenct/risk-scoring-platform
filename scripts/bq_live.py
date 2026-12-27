"""Live run of the batch pipeline against a real BigQuery project (``make bq-live``).

Opt-in: needs ``WAREHOUSE_BACKEND`` credentials as in docs/SETUP.md (``GCP_PROJECT``,
``BQ_DATASET``, ``GOOGLE_APPLICATION_CREDENTIALS``). It uses synthetic data, never the real
dataset, and works in its own folder (``data/bq-live/`` by default), so ``models/`` and
``data/warehouse.duckdb`` of the repository are not touched.

Why the calendar is shifted: the BigQuery sandbox drops partitions older than 60 days without
an error (the load job succeeds, the partition is gone). The real test period is in 2018, so
this run moves the synthetic calendar so that the last test day is today (UTC). That only
changes the dates; features use time differences, so scores do not change. The result must be
reported as "synthetic data, shifted calendar".

Steps: generate and train, backfill the 32 test days into a DuckDB warehouse and into
BigQuery, compare the two, rerun two days on BigQuery (idempotency), compute drift (simulated
on the last days) into BigQuery, and check that writing an empty frame removes a partition.
The last line is ``BQ LIVE PASS`` or ``BQ LIVE FAIL``.

Data written to the dataset: tables ``features_daily``, ``predictions_daily`` and
``drift_daily`` (the sandbox expires them after 60 days) and a scratch table that is deleted.
"""

from __future__ import annotations

import argparse
import logging
import shutil
import sys
import time
import warnings
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd

from riskplat.batch.backfill import date_range, dates_of_test_split, run_backfill
from riskplat.config import Config, ConfigError, load_config
from riskplat.data.synthetic import DEFAULT_SEED, OUTPUT_FILENAME, generate, write_parquet
from riskplat.drift import monitor
from riskplat.models.train import train_all
from riskplat.warehouse import Warehouse, get_warehouse
from riskplat.warehouse.base import WarehouseError

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_WORKDIR = REPO_ROOT / "data" / "bq-live"
WORKDIR_MARKER = ".riskplat-bq-live"
ROWS_PER_DAY = 300
RETRIES = 2
SCORE_TOLERANCE = 1e-12
PREDICTIONS_SQL = (
    "SELECT TransactionID, score, decision, model_version FROM predictions_daily "
    "WHERE score_date = $day ORDER BY TransactionID"
)
TABLES = ("features_daily", "predictions_daily")

logger = logging.getLogger("bq_live")


def shifted_start_date(today: date, last_day_index: int) -> date:
    """Calendar start so that day ``last_day_index`` (the last test day) falls on ``today``."""
    return today - timedelta(days=last_day_index)


def prepare_workdir(workdir: Path) -> None:
    """Empty ``workdir``. Only an empty folder or one made by this script is removed."""
    if workdir.exists():
        if not (workdir / WORKDIR_MARKER).is_file() and any(workdir.iterdir()):
            raise SystemExit(
                f"Refusing to use {workdir}: it is not empty and was not created by this "
                f"script (no {WORKDIR_MARKER} file). Choose another --workdir."
            )
        shutil.rmtree(workdir)
    workdir.mkdir(parents=True)
    (workdir / WORKDIR_MARKER).write_text("created by scripts/bq_live.py\n", encoding="utf-8")


class Report:
    """Collects named checks and prints them."""

    def __init__(self) -> None:
        self.checks: list[tuple[str, bool, str]] = []

    def check(self, name: str, ok: bool, detail: str) -> None:
        self.checks.append((name, ok, detail))
        print(f"  [{'ok' if ok else 'FAIL'}] {name}: {detail}", flush=True)

    @property
    def ok(self) -> bool:
        return all(ok for _, ok, _ in self.checks)


def _count(wh: Warehouse, table: str, first: date, last: date) -> int:
    """Rows in the run's date range (older partitions from earlier runs are ignored)."""
    sql = f"SELECT count(*) AS n FROM {table} WHERE score_date BETWEEN $first AND $last"
    return int(wh.read_sql(sql, {"first": first, "last": last})["n"].iloc[0])


def _days(wh: Warehouse, table: str, first: date, last: date) -> int:
    sql = (
        f"SELECT count(DISTINCT score_date) AS n FROM {table} "
        "WHERE score_date BETWEEN $first AND $last"
    )
    return int(wh.read_sql(sql, {"first": first, "last": last})["n"].iloc[0])


def _same_predictions(left: pd.DataFrame, right: pd.DataFrame) -> bool:
    left = left.reset_index(drop=True)
    right = right.reset_index(drop=True)
    if len(left) != len(right):
        return False
    same_keys = (
        (left["TransactionID"] == right["TransactionID"]).all()
        and (left["decision"] == right["decision"]).all()
        and (left["model_version"] == right["model_version"]).all()
    )
    return bool(same_keys and (left["score"] - right["score"]).abs().max() < SCORE_TOLERANCE)


def check_empty_partition_delete(bq: Warehouse, today: date, report: Report) -> None:
    """Writing an empty frame must remove the partition (the sandbox path without DML)."""
    from riskplat.warehouse.bigquery_wh import BigQueryWarehouse
    from riskplat.warehouse.bq_check import SCRATCH_SPEC, SCRATCH_TABLE

    assert isinstance(bq, BigQueryWarehouse)
    scratch = BigQueryWarehouse(bq.client, bq.project, bq.dataset, {SCRATCH_TABLE: SCRATCH_SPEC})
    frame = pd.DataFrame({"score_date": [today, today], "note": ["a", "b"]})
    try:
        scratch.write_partition(SCRATCH_TABLE, today, frame)
        before = scratch.partition_exists(SCRATCH_TABLE, today)
        scratch.write_partition(SCRATCH_TABLE, today, frame.iloc[0:0])
        after = scratch.partition_exists(SCRATCH_TABLE, today)
        scratch.write_partition(SCRATCH_TABLE, today, frame)
        again = scratch.partition_exists(SCRATCH_TABLE, today)
    finally:
        scratch.client.delete_table(scratch.table_id(SCRATCH_TABLE), not_found_ok=True)
    report.check(
        "empty frame removes the partition",
        before and not after and again,
        f"exists after write={before}, after empty write={after}, after rewrite={again}",
    )


def run(workdir: Path) -> Report:
    report = Report()
    today = datetime.now(UTC).date()
    base = load_config()
    if not base.gcp_project:
        raise SystemExit("GCP_PROJECT is not set. See docs/SETUP.md (section BigQuery sandbox).")
    cfg_bq: Config = base.model_copy(
        update={
            "root": workdir,
            "data_source": "synthetic",
            "warehouse_backend": "bigquery",
            "start_date": shifted_start_date(today, base.splits.test_end),
            "drift": base.drift.model_copy(update={"simulate": True}),
        }
    )
    cfg_duck = cfg_bq.model_copy(update={"warehouse_backend": "duckdb"})
    first, last = dates_of_test_split(cfg_bq)
    days = date_range(first, last)
    print(
        f"project={cfg_bq.gcp_project} dataset={cfg_bq.bq_dataset} calendar start="
        f"{cfg_bq.start_date} test days {first}..{last} ({len(days)} days), synthetic data, "
        f"simulated drift on the last {cfg_bq.drift.simulate_last_days} days",
        flush=True,
    )

    raw = generate(n_days=cfg_bq.splits.test_end + 1, rows_per_day=ROWS_PER_DAY, seed=DEFAULT_SEED)
    write_parquet(raw, cfg_bq.synthetic_dir / OUTPUT_FILENAME)
    train_all(cfg_bq, raw=raw)
    duck = get_warehouse(cfg_duck)
    bq = get_warehouse(cfg_bq)

    for label, wh, cfg in (("duckdb", duck, cfg_duck), ("bigquery", bq, cfg_bq)):
        started = time.perf_counter()
        outcome = run_backfill(days, cfg, retries=RETRIES, raw=raw, warehouse=wh)
        report.check(
            f"backfill {label}",
            outcome.ok,
            f"{len(outcome.succeeded)} of {len(days)} days in "
            f"{time.perf_counter() - started:.0f} s"
            + (f"; failed: {outcome.failed}" if outcome.failed else ""),
        )

    for table in TABLES:
        n_duck, n_bq = _count(duck, table, first, last), _count(bq, table, first, last)
        report.check(
            f"{table} row counts",
            n_duck == n_bq and _days(bq, table, first, last) == len(days),
            f"duckdb {n_duck} rows, bigquery {n_bq} rows in "
            f"{_days(bq, table, first, last)} partitions (expected {len(days)})",
        )

    mismatched = [
        str(day)
        for day in days
        if not _same_predictions(
            duck.read_sql(PREDICTIONS_SQL, {"day": day}), bq.read_sql(PREDICTIONS_SQL, {"day": day})
        )
    ]
    report.check(
        "predictions equal to duckdb",
        not mismatched,
        f"{len(days) - len(mismatched)} of {len(days)} days identical (score tolerance "
        f"{SCORE_TOLERANCE:g})" + (f"; differ on {mismatched}" if mismatched else ""),
    )

    before = {table: _count(bq, table, first, last) for table in TABLES}
    partition_before = bq.read_sql(PREDICTIONS_SQL, {"day": first})
    run_backfill([first, last], cfg_bq, retries=RETRIES, raw=raw, warehouse=bq)
    after = {table: _count(bq, table, first, last) for table in TABLES}
    partition_after = bq.read_sql(PREDICTIONS_SQL, {"day": first})
    report.check(
        "idempotent rerun on bigquery",
        before == after and partition_before.equals(partition_after),
        f"{first} and {last} scored twice: counts {before} -> {after}, "
        f"first partition identical={partition_before.equals(partition_after)}",
    )

    failed = monitor.run_all(cfg_bq, days, bq)
    drift = monitor.read_drift(bq)
    report.check(
        "drift written to bigquery",
        not failed and len(drift) > 0 and bool(drift["simulated"].any()),
        f"{len(drift)} rows, {int(drift['simulated'].sum())} labelled simulated, "
        f"failed days: {failed}",
    )
    report.check(
        "partition_exists",
        bq.partition_exists("predictions_daily", last)
        and not bq.partition_exists("predictions_daily", first - timedelta(days=1)),
        f"{last} present, {first - timedelta(days=1)} absent",
    )
    check_empty_partition_delete(bq, today, report)
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Live BigQuery run of the batch pipeline.")
    parser.add_argument(
        "--workdir", type=Path, default=DEFAULT_WORKDIR, help="default data/bq-live"
    )
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore", module="google")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s %(message)s")
    try:
        prepare_workdir(args.workdir)
        report = run(args.workdir)
    except (ConfigError, WarehouseError) as exc:
        print(f"BQ LIVE FAIL: {exc}")
        return 1
    except Exception as exc:  # noqa: BLE001 - API errors (permissions, missing dataset) are reported
        print(f"BQ LIVE FAIL: {type(exc).__name__}: {exc}")
        return 1
    failed = [name for name, ok, _ in report.checks if not ok]
    print("BQ LIVE PASS" if not failed else f"BQ LIVE FAIL ({len(failed)} checks failed)")
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
