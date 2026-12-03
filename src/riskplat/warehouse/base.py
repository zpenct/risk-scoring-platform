"""Warehouse interface and the table definitions shared by all backends.

``write_partition`` replaces one ``score_date`` partition as a unit, so running a batch task
twice for the same date gives the same table (docs/ARCHITECTURE.md section 6).

Column types are given as neutral names (``LogicalType``). Each backend maps them to its own
SQL types. ``features_daily`` has a fixed key prefix and then one column per model feature; its
feature columns are taken from the first DataFrame written and must not change afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Literal, Protocol, runtime_checkable

import pandas as pd

LogicalType = Literal["date", "int64", "float64", "string", "bool", "timestamp"]

PARTITION_COLUMN = "score_date"


class WarehouseError(Exception):
    """Raised for invalid writes, unknown tables, or a backend that is not set up."""


@dataclass(frozen=True)
class TableSpec:
    """Fixed columns of a table. ``open_ended`` tables accept extra columns on first write."""

    name: str
    columns: tuple[tuple[str, LogicalType], ...]
    open_ended: bool = False

    @property
    def column_names(self) -> list[str]:
        return [name for name, _ in self.columns]


FEATURES_DAILY = TableSpec(
    "features_daily",
    (("score_date", "date"), ("TransactionID", "int64"), ("card_uid", "string")),
    open_ended=True,
)
PREDICTIONS_DAILY = TableSpec(
    "predictions_daily",
    (
        ("score_date", "date"),
        ("TransactionID", "int64"),
        ("score", "float64"),
        ("decision", "string"),
        ("model_version", "string"),
        ("threshold", "float64"),
        ("scored_at", "timestamp"),  # UTC, stored without time zone
    ),
)
DRIFT_DAILY = TableSpec(
    "drift_daily",
    (
        ("score_date", "date"),
        ("feature", "string"),
        ("psi", "float64"),
        ("status", "string"),
        ("simulated", "bool"),
    ),
)
TABLES: dict[str, TableSpec] = {t.name: t for t in (FEATURES_DAILY, PREDICTIONS_DAILY, DRIFT_DAILY)}


@runtime_checkable
class Warehouse(Protocol):
    """Date-partitioned storage for batch outputs."""

    def write_partition(self, table: str, partition_date: date, df: pd.DataFrame) -> int:
        """Replace the partition of ``partition_date`` with ``df``; return the row count.

        All rows of ``df`` must have ``score_date == partition_date``. On failure the previous
        content of the partition is unchanged.
        """
        ...

    def read_sql(self, sql: str, params: dict | None = None) -> pd.DataFrame:
        """Run a query with named parameters and return the result."""
        ...

    def partition_exists(self, table: str, partition_date: date) -> bool:
        """True if the table has at least one row for ``partition_date``."""
        ...


def table_spec(table: str) -> TableSpec:
    try:
        return TABLES[table]
    except KeyError:
        raise WarehouseError(f"Unknown table {table!r}. Known tables: {sorted(TABLES)}") from None


def logical_type_of(series: pd.Series) -> LogicalType:
    """Neutral column type of a pandas Series (used for the open-ended feature columns)."""
    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        return "bool"
    if pd.api.types.is_integer_dtype(dtype):
        return "int64"
    if pd.api.types.is_float_dtype(dtype):
        return "float64"
    if pd.api.types.is_datetime64_any_dtype(dtype):
        return "timestamp"
    if pd.api.types.is_string_dtype(dtype) or pd.api.types.is_object_dtype(dtype):
        return "string"
    raise WarehouseError(f"Column {series.name!r} has unsupported dtype {dtype}")


def resolve_columns(spec: TableSpec, df: pd.DataFrame) -> list[tuple[str, LogicalType]]:
    """Columns of the table for a first write: fixed columns, then extra ones if open-ended.

    Raises ``WarehouseError`` if a fixed column is missing, or if ``df`` has columns outside a
    closed table.
    """
    missing = [c for c in spec.column_names if c not in df.columns]
    if missing:
        raise WarehouseError(f"{spec.name}: DataFrame is missing columns {missing}")
    extra = [c for c in df.columns if c not in spec.column_names]
    if extra and not spec.open_ended:
        raise WarehouseError(f"{spec.name}: unexpected columns {extra}")
    return [*spec.columns, *((c, logical_type_of(df[c])) for c in extra)]


def check_partition_rows(table: str, partition_date: date, df: pd.DataFrame) -> None:
    """Fail unless every row belongs to ``partition_date`` (prevents writing into a wrong day)."""
    if PARTITION_COLUMN not in df.columns:
        raise WarehouseError(f"{table}: DataFrame has no {PARTITION_COLUMN} column")
    dates = pd.to_datetime(df[PARTITION_COLUMN]).dt.date
    wrong = dates[dates != partition_date]
    if len(wrong):
        raise WarehouseError(
            f"{table}: {len(wrong)} rows have {PARTITION_COLUMN} other than {partition_date} "
            f"(first: {wrong.iloc[0]})"
        )
