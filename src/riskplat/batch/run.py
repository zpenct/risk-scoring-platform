"""Run the whole batch chain for one date without Airflow.

    python -m riskplat.batch.run --date 2018-04-30

Used by ``make backfill`` (when Airflow is not running), ``make demo`` and the tests.
"""

from __future__ import annotations

import argparse
import logging
from datetime import date
from typing import Any

import pandas as pd

from riskplat.batch import tasks
from riskplat.config import Config, ConfigError, load_config
from riskplat.data.ingest import DataError
from riskplat.models.registry import RegistryError
from riskplat.warehouse import Warehouse, WarehouseError

logger = logging.getLogger(__name__)


def run_date(
    score_date: date | str,
    cfg: Config,
    raw: pd.DataFrame | None = None,
    warehouse: Warehouse | None = None,
) -> dict[str, Any]:
    """Run build_features, batch_predict, publish_to_warehouse and quality_check in order.

    ``raw`` (the loaded transactions) and ``warehouse`` can be passed in to reuse them across
    dates. Returns the quality summary. Running it twice for a date gives the same result.
    """
    day = tasks.as_date(score_date)
    raw = tasks.load_raw(cfg, raw)
    tasks.build_features(day, cfg, raw)
    tasks.batch_predict(day, cfg)
    tasks.publish_to_warehouse(day, cfg, warehouse)
    return tasks.quality_check(day, cfg, raw, warehouse)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Score one date with the current model.")
    parser.add_argument("--date", required=True, help="score date, YYYY-MM-DD")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    try:
        summary = run_date(args.date, load_config())
    except (tasks.BatchError, DataError, ConfigError, RegistryError, WarehouseError) as exc:
        logger.error("batch_run_failed date=%s reason=%s", args.date, exc)
        return 1
    logger.info("batch_run_ok %s", " ".join(f"{k}={v}" for k, v in summary.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
