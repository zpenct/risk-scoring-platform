"""Pick the warehouse backend from the configuration (``WAREHOUSE_BACKEND``)."""

from __future__ import annotations

from riskplat.config import Config
from riskplat.warehouse.base import Warehouse, WarehouseError
from riskplat.warehouse.duckdb_wh import DuckDBWarehouse


def get_warehouse(cfg: Config, *, read_only: bool = False) -> Warehouse:
    """Return the backend named by ``cfg.warehouse_backend``.

    DuckDB needs nothing. BigQuery is opt-in: it needs the ``bigquery`` extra, ``GCP_PROJECT``
    and credentials, and raises ``WarehouseError`` naming whatever is missing.

    ``read_only`` opens DuckDB in read-only mode. The BigQuery backend has no such mode; callers
    that pass ``read_only=True`` must only call ``read_sql`` on it (the MCP tools do).
    """
    if cfg.warehouse_backend == "duckdb":
        return DuckDBWarehouse(cfg.warehouse_path, read_only=read_only)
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
