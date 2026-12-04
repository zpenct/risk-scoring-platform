"""Backfill the daily scoring chain over a range of dates (default: the whole test period).

    python -m riskplat.batch.backfill [--start YYYY-MM-DD] [--end YYYY-MM-DD] [--engine auto]

Engines:
* ``airflow``: ``airflow dags backfill daily_scoring`` inside the running scheduler container.
* ``cli``: a plain loop over ``riskplat.batch.run.run_date`` (no Airflow, no network). Used by
  ``make demo`` and CI.
* ``auto`` (default): ``airflow`` when the scheduler container is running and the warehouse is
  DuckDB (the containers write to DuckDB), otherwise ``cli``.

Every date is idempotent (files replaced, partitions overwritten), so a failed date is simply
retried, and running the whole backfill twice gives the same final state.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

import pandas as pd

from riskplat.batch import tasks
from riskplat.batch.run import run_date
from riskplat.config import Config, ConfigError, load_config
from riskplat.data.ingest import DataError
from riskplat.warehouse import Warehouse

logger = logging.getLogger(__name__)

DAG_ID = "daily_scoring"
SCHEDULER_SERVICE = "airflow-scheduler"
DEFAULT_RETRIES = 2  # same as the DAG's default_args
DEFAULT_RETRY_DELAY_SECONDS = 5.0
DOCKER_CHECK_TIMEOUT_SECONDS = 20

RunDate = Callable[..., dict[str, Any]]


@dataclass
class BackfillResult:
    succeeded: list[date] = field(default_factory=list)
    failed: dict[date, str] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.failed


def dates_of_test_split(cfg: Config) -> tuple[date, date]:
    """First and last date of the test split (the days the daily DAG covers)."""
    first = cfg.start_date + timedelta(days=cfg.splits.test_start)
    last = cfg.start_date + timedelta(days=cfg.splits.test_end)
    return first, last


def date_range(start: date, end: date) -> list[date]:
    if end < start:
        raise ValueError(f"end {end} is before start {start}")
    return [start + timedelta(days=i) for i in range((end - start).days + 1)]


def run_backfill(
    dates: list[date],
    cfg: Config,
    *,
    retries: int = DEFAULT_RETRIES,
    retry_delay_seconds: float = DEFAULT_RETRY_DELAY_SECONDS,
    raw: pd.DataFrame | None = None,
    warehouse: Warehouse | None = None,
    runner: RunDate = run_date,
) -> BackfillResult:
    """Run the chain for each date in order. A failing date is retried ``retries`` times.

    Retrying is safe because every step replaces its output. After the retries a date is
    recorded as failed and the loop continues with the next date, like an Airflow backfill.
    """
    raw = tasks.load_raw(cfg, raw)
    result = BackfillResult()
    for day in dates:
        for attempt in range(retries + 1):
            try:
                runner(day, cfg, raw=raw, warehouse=warehouse)
            except Exception as exc:  # noqa: BLE001 - any task failure is retried, then reported
                logger.warning(
                    "backfill_attempt_failed date=%s attempt=%d/%d reason=%s",
                    day,
                    attempt + 1,
                    retries + 1,
                    exc,
                )
                if attempt == retries:
                    result.failed[day] = str(exc)
                elif retry_delay_seconds > 0:
                    time.sleep(retry_delay_seconds)
            else:
                result.succeeded.append(day)
                break
    logger.info(
        "backfill_done engine=cli dates=%d succeeded=%d failed=%d",
        len(dates),
        len(result.succeeded),
        len(result.failed),
    )
    return result


def airflow_is_running() -> bool:
    """True if the Airflow scheduler container is running. Any docker problem means False."""
    try:
        out = subprocess.run(
            ["docker", "compose", "ps", "--status", "running", "-q", SCHEDULER_SERVICE],
            capture_output=True,
            text=True,
            timeout=DOCKER_CHECK_TIMEOUT_SECONDS,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return bool(out.stdout.strip())


def run_airflow_backfill(start: date, end: date) -> int:
    """Run ``airflow dags backfill`` in the scheduler container; return its exit code."""
    command = [
        "docker",
        "compose",
        "exec",
        "-T",
        SCHEDULER_SERVICE,
        "airflow",
        "dags",
        "backfill",
        DAG_ID,
        "--start-date",
        start.isoformat(),
        "--end-date",
        end.isoformat(),
        "--reset-dagruns",
        "--yes",
    ]
    logger.info("backfill_start engine=airflow start=%s end=%s", start, end)
    return subprocess.run(command, check=False).returncode


def choose_engine(requested: str, cfg: Config) -> str:
    if requested != "auto":
        return requested
    if cfg.warehouse_backend != "duckdb":
        logger.info("backfill_engine engine=cli backend=%s", cfg.warehouse_backend)
        return "cli"
    return "airflow" if airflow_is_running() else "cli"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Backfill daily scoring over the test period.")
    parser.add_argument("--start", help="first date, YYYY-MM-DD (default: first test day)")
    parser.add_argument("--end", help="last date, YYYY-MM-DD (default: last test day)")
    parser.add_argument("--engine", choices=["auto", "airflow", "cli"], default="auto")
    parser.add_argument("--retries", type=int, default=DEFAULT_RETRIES)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    try:
        cfg = load_config()
        first, last = dates_of_test_split(cfg)
        start = tasks.as_date(args.start) if args.start else first
        end = tasks.as_date(args.end) if args.end else last
        dates = date_range(start, end)
        engine = choose_engine(args.engine, cfg)
        if engine == "airflow":
            return run_airflow_backfill(start, end)
        result = run_backfill(dates, cfg, retries=args.retries)
    except (tasks.BatchError, DataError, ConfigError, ValueError) as exc:
        logger.error("backfill_failed reason=%s", exc)
        return 1
    for day, reason in result.failed.items():
        logger.error("backfill_date_failed date=%s reason=%s", day, reason)
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
