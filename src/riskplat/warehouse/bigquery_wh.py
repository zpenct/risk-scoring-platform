"""BigQuery warehouse (opt-in: ``WAREHOUSE_BACKEND=bigquery``).

Needs the ``bigquery`` extra, ``GCP_PROJECT`` and credentials (``GOOGLE_APPLICATION_CREDENTIALS``
or ``gcloud auth application-default login``). Setup is in docs/SETUP.md (section BigQuery sandbox).

* Tables are day-partitioned on ``score_date`` and created on first write.
* ``write_partition`` is a load job into ``table$YYYYMMDD`` with ``WRITE_TRUNCATE``: the partition
  is replaced as a unit, so a rerun gives the same table. No streaming inserts (the free sandbox
  does not allow them) and no DML.
* BigQuery sandbox: tables and partitions expire after 60 days. Re-run the backfill to recreate
  them; do not treat the sandbox as permanent storage.

``read_sql`` accepts the same SQL as the DuckDB backend: ``$name`` parameters become ``@name`` and
the known table names are qualified with ``project.dataset``.
"""

from __future__ import annotations

import logging
import re
from datetime import date, datetime
from pathlib import Path
from typing import Any

import pandas as pd
from google.api_core.exceptions import NotFound
from google.cloud import bigquery

from riskplat.config import Config
from riskplat.warehouse.base import (
    PARTITION_COLUMN,
    TABLES,
    LogicalType,
    TableSpec,
    WarehouseError,
    check_partition_rows,
    resolve_columns,
)

logger = logging.getLogger(__name__)

BQ_TYPES: dict[LogicalType, str] = {
    "date": "DATE",
    "int64": "INT64",
    "float64": "FLOAT64",
    "string": "STRING",
    "bool": "BOOL",
    "timestamp": "TIMESTAMP",
}
_PARAMETER = re.compile(r"\$([A-Za-z_]\w*)")


def _decorator(partition_date: date) -> str:
    return partition_date.strftime("%Y%m%d")


def _parameter_type(value: Any) -> str:
    # bool before int (bool is an int subclass); datetime before date (datetime is a date).
    if isinstance(value, bool):
        return "BOOL"
    if isinstance(value, int):
        return "INT64"
    if isinstance(value, float):
        return "FLOAT64"
    if isinstance(value, str):
        return "STRING"
    if isinstance(value, datetime):
        return "TIMESTAMP"
    if isinstance(value, date):
        return "DATE"
    raise WarehouseError(f"Unsupported query parameter type {type(value).__name__}")


class BigQueryWarehouse:
    """``Warehouse`` implementation on BigQuery."""

    def __init__(
        self,
        client: Any,
        project: str,
        dataset: str,
        extra_tables: dict[str, TableSpec] | None = None,
    ) -> None:
        self.client = client
        self.project = project
        self.dataset = dataset
        self.tables = {**TABLES, **(extra_tables or {})}

    @classmethod
    def from_config(cls, cfg: Config) -> BigQueryWarehouse:
        """Build a client from the configuration. Errors name the missing setting."""
        if not cfg.gcp_project:
            raise WarehouseError(
                "WAREHOUSE_BACKEND=bigquery needs GCP_PROJECT (your Google Cloud project id). "
                "Set it in .env; see docs/SETUP.md (section BigQuery sandbox)."
            )
        credentials = cfg.google_application_credentials
        try:
            if credentials is not None:
                if not Path(credentials).is_file():
                    raise WarehouseError(
                        f"GOOGLE_APPLICATION_CREDENTIALS points to {credentials}, "
                        "which is not a file. Set it to your service-account JSON key."
                    )
                client = bigquery.Client.from_service_account_json(
                    str(credentials), project=cfg.gcp_project
                )
            else:
                client = bigquery.Client(project=cfg.gcp_project)
        except WarehouseError:
            raise
        except Exception as exc:  # google.auth.exceptions.DefaultCredentialsError and friends
            raise WarehouseError(
                "No usable Google credentials. Set GOOGLE_APPLICATION_CREDENTIALS to a "
                "service-account JSON key, or run `gcloud auth application-default login`. "
                f"Details: {exc}"
            ) from exc
        return cls(client, cfg.gcp_project, cfg.bq_dataset)

    # Names

    def _spec(self, table: str) -> TableSpec:
        try:
            return self.tables[table]
        except KeyError:
            raise WarehouseError(
                f"Unknown table {table!r}. Known tables: {sorted(self.tables)}"
            ) from None

    def table_id(self, table: str) -> str:
        return f"{self.project}.{self.dataset}.{table}"

    # Tables

    def _schema(self, columns: list[tuple[str, LogicalType]]) -> list[Any]:
        return [bigquery.SchemaField(name, BQ_TYPES[kind]) for name, kind in columns]

    def _ensure_table(self, spec: TableSpec, df: pd.DataFrame) -> None:
        """Create the day-partitioned table if it does not exist."""
        table_id = self.table_id(spec.name)
        try:
            existing = self.client.get_table(table_id)
        except NotFound:
            pass
        else:
            names = {field.name for field in existing.schema}
            if names != set(df.columns):
                raise WarehouseError(
                    f"{spec.name}: DataFrame columns do not match the table "
                    f"(missing {sorted(names - set(df.columns))}, "
                    f"unexpected {sorted(set(df.columns) - names)})"
                )
            return
        table = bigquery.Table(table_id, schema=self._schema(resolve_columns(spec, df)))
        table.time_partitioning = bigquery.TimePartitioning(
            type_=bigquery.TimePartitioningType.DAY, field=PARTITION_COLUMN
        )
        try:
            self.client.create_table(table)
        except NotFound as exc:
            raise WarehouseError(
                f"Dataset {self.project}.{self.dataset} does not exist. Create it first "
                f"(BQ_DATASET={self.dataset}); see docs/SETUP.md (section BigQuery sandbox)."
            ) from exc
        logger.info("warehouse_table_created backend=bigquery table=%s", table_id)

    @staticmethod
    def _prepare(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
        """Column order of the table, python dates for DATE, UTC for naive timestamps."""
        out = df[columns].copy()
        out[PARTITION_COLUMN] = pd.to_datetime(out[PARTITION_COLUMN]).dt.date
        for name in out.columns:
            series = out[name]
            if pd.api.types.is_datetime64_any_dtype(series) and series.dt.tz is None:
                out[name] = series.dt.tz_localize("UTC")
        return out

    # Warehouse protocol

    def write_partition(self, table: str, partition_date: date, df: pd.DataFrame) -> int:
        spec = self._spec(table)
        check_partition_rows(table, partition_date, df)
        destination = f"{self.table_id(table)}${_decorator(partition_date)}"
        if df.empty:
            # Replacing a partition with nothing: drop the partition (no DML needed).
            try:
                self.client.delete_table(destination)
            except NotFound:
                pass
            return 0
        self._ensure_table(spec, df)
        columns = resolve_columns(spec, df)
        job_config = bigquery.LoadJobConfig(
            write_disposition=bigquery.WriteDisposition.WRITE_TRUNCATE,
            schema=self._schema(columns),
        )
        data = self._prepare(df, [name for name, _ in columns])
        job = self.client.load_table_from_dataframe(data, destination, job_config=job_config)
        job.result()
        logger.info(
            "warehouse_partition_written backend=bigquery table=%s date=%s rows=%d",
            table,
            partition_date,
            len(df),
        )
        return len(df)

    def _qualify(self, sql: str) -> str:
        """``$name`` -> ``@name`` and bare table names -> ``project.dataset.table``."""
        sql = _PARAMETER.sub(r"@\1", sql)
        for name in self.tables:
            pattern = rf"(?<![\w.`]){re.escape(name)}(?![\w`])"
            sql = re.sub(pattern, f"`{self.table_id(name)}`", sql)
        return sql

    def read_sql(self, sql: str, params: dict | None = None) -> pd.DataFrame:
        parameters = [
            bigquery.ScalarQueryParameter(name, _parameter_type(value), value)
            for name, value in (params or {}).items()
        ]
        job_config = bigquery.QueryJobConfig(query_parameters=parameters)
        frame = self.client.query(self._qualify(sql), job_config=job_config).to_dataframe()
        # Same shape as the DuckDB backend: timestamps without a time zone (UTC).
        for name in frame.columns:
            series = frame[name]
            if pd.api.types.is_datetime64_any_dtype(series) and series.dt.tz is not None:
                frame[name] = series.dt.tz_convert("UTC").dt.tz_localize(None)
        return frame

    def partition_exists(self, table: str, partition_date: date) -> bool:
        self._spec(table)
        sql = f"SELECT COUNT(*) AS n FROM {table} WHERE {PARTITION_COLUMN} = $day"
        try:
            frame = self.read_sql(sql, {"day": partition_date})
        except NotFound:
            return False
        return bool(frame["n"].iloc[0] > 0)
