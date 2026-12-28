"""Read-only data for the dashboard. No Streamlit imports, so it can be tested directly.

Everything goes through ``AnalystTools`` (the agent's tools) or the same read-only warehouse
they open, so the dashboard shows exactly what the agent can see and cannot change anything.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any

import duckdb
import pandas as pd
import yaml

from riskplat.calendar import day_index_for_date
from riskplat.config import DEFAULT_CONFIG_PATH, PROJECT_ROOT, Config, ConfigError
from riskplat.mcp_server.tools import AnalystTools, is_error
from riskplat.models.registry import RegistryError, get_current, list_versions
from riskplat.serving.schemas import FIELD_TO_COLUMN
from riskplat.warehouse import WarehouseError
from riskplat.warehouse.base import DRIFT_DAILY, FEATURES_DAILY, PREDICTIONS_DAILY

logger = logging.getLogger(__name__)

SECONDS_PER_DAY = 86_400
SECONDS_PER_HOUR = 3_600
SPLITS = ("train", "val", "test")
EXAMPLE_REQUEST = Path("docs") / "examples" / "score_request.json"
RELEASES_DIR = "releases"
AGENT_REPORTS_DIR = "agent"
READ_ERRORS = (WarehouseError, duckdb.Error, ConfigError, OSError)
DEMO_WORKDIR = PROJECT_ROOT / "data" / "demo"
DEMO_MARKER = ".riskplat-demo"  # written by scripts/demo.py
DEMO_CONFIG = Path("config") / "default.yaml"


class DemoNotFoundError(Exception):
    """``make demo`` has not been run, so there is nothing to show with ``--demo``."""


def demo_config_path(workdir: Path = DEMO_WORKDIR) -> Path:
    """Config file that points at the folder of ``make demo`` (written on every call).

    The demo keeps its data, models and reports under ``data/demo/`` with the default relative
    paths, on synthetic data and DuckDB. A copy of ``config/default.yaml`` placed in
    ``data/demo/config/`` makes that folder the root, so the dashboard and the agent's MCP
    server (``--config``) both read the demo's results. Only this file is written.
    """
    if not (workdir / DEMO_MARKER).is_file():
        raise DemoNotFoundError(f"No demo results in {workdir}. Run `make demo` first.")
    settings = yaml.safe_load(DEFAULT_CONFIG_PATH.read_text(encoding="utf-8"))
    settings["data_source"] = "synthetic"
    settings["warehouse_backend"] = "duckdb"
    path = workdir / DEMO_CONFIG
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(settings, sort_keys=False), encoding="utf-8")
    return path


@dataclass
class Overview:
    """What the dashboard is looking at, for the header and the overview page."""

    warehouse_backend: str
    current_model: str | None
    model_data_source: str | None
    model_versions: list[str]
    first_day: date | None = None
    last_day: date | None = None
    days_scored: int = 0
    rows_scored: int = 0
    rows_blocked: int = 0
    drift_days: int = 0
    critical_days: int = 0
    simulated_days: int = 0
    problems: list[str] = field(default_factory=list)

    @property
    def has_batch_results(self) -> bool:
        return self.rows_scored > 0


def open_tools(cfg: Config) -> AnalystTools:
    """The agent's read-only tools bound to ``cfg`` (the warehouse opens on first use)."""
    return AnalystTools(cfg=cfg)


def _query(tools: AnalystTools, sql: str, params: dict[str, Any] | None = None) -> pd.DataFrame:
    return tools.warehouse.read_sql(sql, params)


def _as_date(value: Any) -> date:
    return value.date() if hasattr(value, "date") else value


def daily_totals(tools: AnalystTools) -> pd.DataFrame:
    """One row per scored day: rows scored, rows blocked, block rate and mean score.

    Empty frame (same columns) when the warehouse has no predictions or cannot be read.
    """
    columns = ["score_date", "scored", "blocked", "block_rate", "mean_score", "model_version"]
    try:
        frame = _query(
            tools,
            "SELECT score_date, count(*) AS scored, "
            "sum(CASE WHEN decision = 'block' THEN 1 ELSE 0 END) AS blocked, "
            "avg(score) AS mean_score, max(model_version) AS model_version "
            f"FROM {PREDICTIONS_DAILY.name} GROUP BY score_date ORDER BY score_date",
        )
    except READ_ERRORS as exc:
        logger.info("ui_daily_totals_unavailable reason=%s", exc)
        return pd.DataFrame(columns=columns)
    if frame.empty:
        return pd.DataFrame(columns=columns)
    frame["score_date"] = frame["score_date"].map(_as_date)
    frame["scored"] = frame["scored"].astype("int64")
    frame["blocked"] = frame["blocked"].astype("int64")
    frame["block_rate"] = frame["blocked"] / frame["scored"]
    frame["mean_score"] = frame["mean_score"].astype("float64")
    return frame[columns].reset_index(drop=True)


def drift_rows(tools: AnalystTools) -> pd.DataFrame:
    """Every ``drift_daily`` row: score_date, feature, psi, status, simulated."""
    columns = ["score_date", "feature", "psi", "status", "simulated"]
    try:
        frame = _query(
            tools,
            f"SELECT score_date, feature, psi, status, simulated FROM {DRIFT_DAILY.name} "
            "ORDER BY score_date, feature",
        )
    except READ_ERRORS as exc:
        logger.info("ui_drift_unavailable reason=%s", exc)
        return pd.DataFrame(columns=columns)
    if frame.empty:
        return pd.DataFrame(columns=columns)
    frame["score_date"] = frame["score_date"].map(_as_date)
    frame["psi"] = frame["psi"].astype("float64")
    frame["simulated"] = frame["simulated"].astype(bool)
    return frame[columns].reset_index(drop=True)


def overview(cfg: Config, tools: AnalystTools) -> Overview:
    """Current model, warehouse backend and totals of the batch and drift tables."""
    versions = list_versions(cfg.models_dir) if cfg.models_dir.is_dir() else []
    try:
        current: str | None = get_current(cfg.models_dir)
    except RegistryError:
        current = None
    result = Overview(
        warehouse_backend=cfg.warehouse_backend,
        current_model=current,
        model_data_source=None,
        model_versions=versions,
    )
    if current is None:
        result.problems.append("No current model (models/CURRENT). Run `make train`.")
    else:
        meta = tools.get_model_metrics(current)
        if not is_error(meta):
            result.model_data_source = meta.get("data_source")
    totals = daily_totals(tools)
    if totals.empty:
        result.problems.append(
            "The warehouse has no predictions. Run `make backfill` (and `make drift`)."
        )
    else:
        result.first_day = totals["score_date"].min()
        result.last_day = totals["score_date"].max()
        result.days_scored = len(totals)
        result.rows_scored = int(totals["scored"].sum())
        result.rows_blocked = int(totals["blocked"].sum())
    drift = drift_rows(tools)
    if not drift.empty:
        per_day = drift.groupby("score_date")
        result.drift_days = per_day.ngroups
        result.critical_days = int(per_day["status"].apply(lambda s: (s == "critical").any()).sum())
        result.simulated_days = int(per_day["simulated"].any().sum())
    return result


def model_table(tools: AnalystTools, versions: list[str]) -> pd.DataFrame:
    """One row per model version and split with the stored metrics."""
    rows: list[dict[str, Any]] = []
    for version in versions:
        meta = tools.get_model_metrics(version)
        if is_error(meta):
            continue
        for split in SPLITS:
            metrics = meta.get("metrics", {}).get(split)
            if not metrics:
                continue
            rows.append(
                {
                    "version": version,
                    "current": meta.get("is_current", False),
                    "model_type": meta.get("model_type"),
                    "data_source": meta.get("data_source"),
                    "split": split,
                    "rows": metrics.get("n"),
                    "fraud_rate": metrics.get("fraud_rate"),
                    "pr_auc": metrics.get("pr_auc"),
                    "recall_at_precision_90": metrics.get("recall_at_precision_90"),
                    "expected_cost": metrics.get("expected_cost"),
                    "false_negatives": metrics.get("false_negatives"),
                    "false_positives": metrics.get("false_positives"),
                    "threshold": meta.get("threshold"),
                    "cost_ratio": meta.get("cost_ratio"),
                }
            )
    return pd.DataFrame(rows)


def latest_report(cfg: Config, folder: str) -> Path | None:
    """Newest Markdown file in ``reports/<folder>/`` (by modification time), if any."""
    directory = cfg.reports_dir / folder
    if not directory.is_dir():
        return None
    files = sorted(directory.glob("*.md"), key=lambda p: p.stat().st_mtime, reverse=True)
    return files[0] if files else None


def example_request(root: Path | None = None) -> dict[str, Any]:
    """The documented example request (``docs/examples/score_request.json``), from ``root``
    (a hosted bundle) when it has one, else from the repository."""
    path = root / EXAMPLE_REQUEST if root is not None else None
    if path is None or not path.is_file():
        path = PROJECT_ROOT / EXAMPLE_REQUEST
    return json.loads(path.read_text(encoding="utf-8"))


def request_from_warehouse(
    tools: AnalystTools, cfg: Config, transaction_id: int, day: date
) -> dict[str, Any] | None:
    """Rebuild a request body for a transaction stored in ``features_daily``.

    ``features_daily`` keeps the raw columns but not ``TransactionDT``; the time is rebuilt from
    the date and ``hour_of_day``, so it is exact to the hour only. Returns ``None`` when the
    transaction is not there.
    """
    try:
        rows = _query(
            tools,
            f"SELECT * FROM {FEATURES_DAILY.name} WHERE score_date = $day AND TransactionID = $tid",
            {"day": day, "tid": int(transaction_id)},
        )
    except READ_ERRORS as exc:
        logger.info("ui_request_lookup_failed reason=%s", exc)
        return None
    if rows.empty:
        return None
    row = rows.iloc[0]
    day_index = day_index_for_date(day, cfg.start_date)
    seconds = day_index * SECONDS_PER_DAY + int(row["hour_of_day"]) * SECONDS_PER_HOUR
    body: dict[str, Any] = {}
    for field_name, column in FIELD_TO_COLUMN.items():
        if field_name == "transaction_dt":
            body[field_name] = int(seconds)
            continue
        value = row[column]
        if value is None or pd.isna(value):
            body[field_name] = None
        elif field_name in ("transaction_id", "card1"):
            body[field_name] = int(value)
        elif isinstance(value, str):
            body[field_name] = value
        else:
            body[field_name] = float(value)
    return body
