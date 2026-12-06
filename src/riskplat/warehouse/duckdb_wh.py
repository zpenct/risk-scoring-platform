"""DuckDB warehouse (default backend, works offline).

One file (``data/warehouse.duckdb``). A connection is opened per call and closed afterwards, so
no process keeps the file locked between Airflow tasks.

``write_partition`` runs ``DELETE`` and ``INSERT`` in one transaction. If the insert fails (for
example a value cannot be cast to the column type), the transaction is rolled back and the old
partition stays as it was.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date
from pathlib import Path

import duckdb
import pandas as pd

from riskplat.warehouse.base import (
    PARTITION_COLUMN,
    LogicalType,
    TableSpec,
    WarehouseError,
    check_partition_rows,
    resolve_columns,
    table_spec,
)

logger = logging.getLogger(__name__)

SQL_TYPES: dict[LogicalType, str] = {
    "date": "DATE",
    "int64": "BIGINT",
    "float64": "DOUBLE",
    "string": "VARCHAR",
    "bool": "BOOLEAN",
    "timestamp": "TIMESTAMP",
}


def _quote(identifier: str) -> str:
    """Quote a column name. Table names come from the fixed ``TABLES`` list, columns from data."""
    return '"' + identifier.replace('"', '""') + '"'


class DuckDBWarehouse:
    """``Warehouse`` implementation on a local DuckDB file."""

    def __init__(self, path: Path | str, read_only: bool = False) -> None:
        """``read_only=True`` opens the file in DuckDB's read-only mode: it never creates the
        file or its folder, and ``write_partition`` raises ``WarehouseError`` (used by the MCP
        server, which must not change anything)."""
        self.path = Path(path)
        self.read_only = read_only

    @contextmanager
    def _connect(self) -> Iterator[duckdb.DuckDBPyConnection]:
        if self.read_only:
            if not self.path.is_file():
                raise WarehouseError(
                    f"Warehouse file {self.path} does not exist. Run `make backfill` to create it."
                )
        else:
            self.path.parent.mkdir(parents=True, exist_ok=True)
        con = duckdb.connect(str(self.path), read_only=self.read_only)
        try:
            yield con
        finally:
            con.close()

    @staticmethod
    def _table_exists(con: duckdb.DuckDBPyConnection, table: str) -> bool:
        row = con.execute(
            "SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [table]
        ).fetchone()
        return bool(row and row[0])

    @staticmethod
    def _existing_columns(con: duckdb.DuckDBPyConnection, table: str) -> list[str]:
        rows = con.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_name = ? ORDER BY ordinal_position",
            [table],
        ).fetchall()
        return [r[0] for r in rows]

    def _ensure_table(
        self, con: duckdb.DuckDBPyConnection, spec: TableSpec, df: pd.DataFrame
    ) -> list[str]:
        """Create the table on first use; return its column names. Rejects a changed schema."""
        if not self._table_exists(con, spec.name):
            columns = resolve_columns(spec, df)
            ddl = ", ".join(f"{_quote(n)} {SQL_TYPES[t]}" for n, t in columns)
            con.execute(f"CREATE TABLE {spec.name} ({ddl})")
            logger.info("warehouse_table_created table=%s columns=%d", spec.name, len(columns))
            return [n for n, _ in columns]
        existing = self._existing_columns(con, spec.name)
        if set(existing) != set(df.columns):
            missing = sorted(set(existing) - set(df.columns))
            extra = sorted(set(df.columns) - set(existing))
            raise WarehouseError(
                f"{spec.name}: DataFrame columns do not match the table "
                f"(missing {missing}, unexpected {extra})"
            )
        return existing

    def write_partition(self, table: str, partition_date: date, df: pd.DataFrame) -> int:
        spec = table_spec(table)
        if self.read_only:
            raise WarehouseError(f"Cannot write {table}: the warehouse was opened read-only")
        check_partition_rows(table, partition_date, df)
        with self._connect() as con:
            columns = self._ensure_table(con, spec, df)
            column_list = ", ".join(_quote(c) for c in columns)
            con.register("incoming", df)
            con.execute("BEGIN TRANSACTION")
            try:
                con.execute(
                    f"DELETE FROM {spec.name} WHERE {_quote(PARTITION_COLUMN)} = ?",
                    [partition_date],
                )
                con.execute(
                    f"INSERT INTO {spec.name} ({column_list}) SELECT {column_list} FROM incoming"
                )
                con.execute("COMMIT")
            except Exception:
                con.execute("ROLLBACK")
                raise
            finally:
                con.unregister("incoming")
        logger.info(
            "warehouse_partition_written backend=duckdb table=%s date=%s rows=%d",
            table,
            partition_date,
            len(df),
        )
        return len(df)

    def read_sql(self, sql: str, params: dict | None = None) -> pd.DataFrame:
        """Run ``sql`` with named parameters (``$name`` in the query, values in ``params``)."""
        with self._connect() as con:
            return con.execute(sql, params or {}).df()

    def partition_exists(self, table: str, partition_date: date) -> bool:
        spec = table_spec(table)
        with self._connect() as con:
            if not self._table_exists(con, spec.name):
                return False
            row = con.execute(
                f"SELECT count(*) FROM {spec.name} WHERE {_quote(PARTITION_COLUMN)} = ?",
                [partition_date],
            ).fetchone()
        return bool(row and row[0] > 0)
