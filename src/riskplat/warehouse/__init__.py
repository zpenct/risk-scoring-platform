"""Date-partitioned warehouse with DuckDB (default) and BigQuery (opt-in) backends."""

from riskplat.warehouse.base import Warehouse, WarehouseError
from riskplat.warehouse.factory import get_warehouse

__all__ = ["Warehouse", "WarehouseError", "get_warehouse"]
