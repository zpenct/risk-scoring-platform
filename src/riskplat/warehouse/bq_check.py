"""Live smoke test of the BigQuery backend (``make bq-check``).

Needs a real GCP project (see docs/SETUP.md). Writes a tiny partition twice into a scratch
table, checks that exactly one copy remains, reads it back and deletes the scratch table. It
never touches ``features_daily`` or ``predictions_daily``. The run date is today (UTC) because
the sandbox expires old partitions.
"""

from __future__ import annotations

import argparse
import logging
from datetime import UTC, date, datetime
from typing import TYPE_CHECKING

import pandas as pd

from riskplat.config import ConfigError, load_config
from riskplat.warehouse.base import TableSpec, WarehouseError

if TYPE_CHECKING:
    from riskplat.warehouse.bigquery_wh import BigQueryWarehouse

logger = logging.getLogger(__name__)

SCRATCH_TABLE = "bq_check_tmp"
SCRATCH_SPEC = TableSpec(SCRATCH_TABLE, (("score_date", "date"), ("note", "string")))
ROWS = 3


def run_check(warehouse: BigQueryWarehouse, day: date) -> None:
    """Write twice, assert one copy, read back, clean up. Raises ``AssertionError`` on failure."""
    frame = pd.DataFrame({"score_date": [day] * ROWS, "note": [f"row {i}" for i in range(ROWS)]})
    try:
        for attempt in (1, 2):
            written = warehouse.write_partition(SCRATCH_TABLE, day, frame)
            assert written == ROWS, f"attempt {attempt}: wrote {written} rows, expected {ROWS}"
        count = warehouse.read_sql(
            f"SELECT COUNT(*) AS n FROM {SCRATCH_TABLE} WHERE score_date = $day", {"day": day}
        )["n"].iloc[0]
        assert count == ROWS, f"{count} rows after writing the same partition twice (want {ROWS})"
        assert warehouse.partition_exists(SCRATCH_TABLE, day), "partition not found after write"
    finally:
        warehouse.client.delete_table(warehouse.table_id(SCRATCH_TABLE), not_found_ok=True)


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Smoke-test the BigQuery warehouse backend.").parse_args(
        argv
    )
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    try:
        from riskplat.warehouse.bigquery_wh import BigQueryWarehouse

        cfg = load_config()
        client_wh = BigQueryWarehouse.from_config(cfg)
        warehouse = BigQueryWarehouse(
            client_wh.client, client_wh.project, client_wh.dataset, {SCRATCH_TABLE: SCRATCH_SPEC}
        )
        run_check(warehouse, datetime.now(UTC).date())
    except ImportError:
        logger.error('bq_check_failed reason=missing extra, run: pip install -e ".[bigquery]"')
        return 1
    except (WarehouseError, ConfigError, AssertionError) as exc:
        logger.error("bq_check_failed reason=%s", exc)
        return 1
    except Exception as exc:  # noqa: BLE001 - API errors (permissions, missing dataset) are reported
        logger.error("bq_check_failed reason=%s: %s", type(exc).__name__, exc)
        return 1
    logger.info("bq_check_ok project=%s dataset=%s", cfg.gcp_project, cfg.bq_dataset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
