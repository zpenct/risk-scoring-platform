"""Pick the warehouse backend from the configuration (``WAREHOUSE_BACKEND``)."""

from __future__ import annotations

from riskplat.config import Config
from riskplat.warehouse.base import Warehouse, WarehouseError
from riskplat.warehouse.duckdb_wh import DuckDBWarehouse


def get_warehouse(cfg: Config) -> Warehouse:
    """Return the backend named by ``cfg.warehouse_backend``.

    DuckDB needs nothing. BigQuery is opt-in: it needs the ``bigquery`` extra, ``GCP_PROJECT``
    and credentials, and raises ``WarehouseError`` naming whatever is missing.
    """
    if cfg.warehouse_backend == "duckdb":
        return DuckDBWarehouse(cfg.warehouse_path)
    if cfg.warehouse_backend == "bigquery":
        try:
            from riskplat.warehouse.bigquery_wh import BigQueryWarehouse
        except ImportError as exc:
            raise WarehouseError(
                "WAREHOUSE_BACKEND=bigquery needs the 'bigquery' extra: "
                'pip install -e ".[bigquery]"'
            ) from exc
        return BigQueryWarehouse.from_config(cfg)
    raise WarehouseError(f"Unknown WAREHOUSE_BACKEND {cfg.warehouse_backend!r}")
