"""Daily batch scoring as plain functions (no Airflow imports).

Each function takes an explicit ``score_date`` and is safe to run twice: files are replaced
(never appended to) and warehouse partitions go through ``Warehouse.write_partition``.

Chain: ``build_features`` -> ``batch_predict`` -> ``publish_to_warehouse`` -> ``quality_check``.

Intermediate files live in ``data/processed/date=YYYY-MM-DD/``:
``features.parquet`` (columns of ``features_daily``), ``predictions.parquet`` (columns of
``predictions_daily``) and ``simulation.json`` (whether simulated drift was injected into the
date, see ``riskplat.drift.simulate``). The drift monitor adds ``drift.parquet``.

Features are computed by the shared ``riskplat.features`` module. The day's transactions are
computed together with the earlier days that can still affect them (the longest feature window,
``MEAN_WINDOW_SECONDS``), so counts and means at the start of a day match a computation over the
whole history.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from riskplat.calendar import SECONDS_PER_DAY, day_index_for_date
from riskplat.config import Config
from riskplat.data import schema
from riskplat.data.ingest import load_transactions
from riskplat.drift.simulate import SIMULATED_COLUMN, inject_from_config
from riskplat.features import MODEL_FEATURES, compute_features
from riskplat.features.build import MEAN_WINDOW_SECONDS
from riskplat.models.registry import ModelBundle, get_current, load_model
from riskplat.warehouse import Warehouse, get_warehouse
from riskplat.warehouse.base import PREDICTIONS_DAILY

logger = logging.getLogger(__name__)

FEATURES_FILE = "features.parquet"
PREDICTIONS_FILE = "predictions.parquet"
SIMULATION_FILE = "simulation.json"
FEATURES_TABLE = "features_daily"
PREDICTIONS_TABLE = "predictions_daily"
DECISION_BLOCK = "block"
DECISION_ALLOW = "allow"
FEATURE_KEY_COLUMNS = ["score_date", schema.ID_COLUMN, "card_uid"]


class BatchError(Exception):
    """Raised when a batch step cannot run (missing input, wrong model data, no data)."""


class NoDataError(BatchError):
    """Raised when no transactions exist for the requested date."""


class QualityError(BatchError):
    """Raised by ``quality_check`` when the outputs are not fit to publish."""


def as_date(value: date | str) -> date:
    """Accept a ``date`` or an ISO string such as Airflow's ``{{ ds }}``."""
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    try:
        return date.fromisoformat(str(value))
    except ValueError:
        raise BatchError(f"score_date must look like YYYY-MM-DD, got {value!r}") from None


def partition_dir(cfg: Config, score_date: date | str) -> Path:
    """Folder of the intermediate files of one date."""
    return cfg.processed_dir / f"date={as_date(score_date).isoformat()}"


def features_path(cfg: Config, score_date: date | str) -> Path:
    return partition_dir(cfg, score_date) / FEATURES_FILE


def predictions_path(cfg: Config, score_date: date | str) -> Path:
    return partition_dir(cfg, score_date) / PREDICTIONS_FILE


def simulation_path(cfg: Config, score_date: date | str) -> Path:
    return partition_dir(cfg, score_date) / SIMULATION_FILE


def read_simulated(cfg: Config, score_date: date | str) -> bool:
    """True if ``build_features`` recorded simulated drift in this date's transactions.

    A date without a marker (scored before drift simulation existed) was not simulated.
    """
    path = simulation_path(cfg, score_date)
    if not path.is_file():
        return False
    return bool(json.loads(path.read_text(encoding="utf-8")).get("simulated", False))


def scored_at_for(score_date: date) -> datetime:
    """Scoring timestamp of a run: ``score_date`` at 00:00 UTC (naive), so reruns are identical."""
    return datetime(score_date.year, score_date.month, score_date.day, tzinfo=UTC).replace(
        tzinfo=None
    )


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Replace ``path`` with ``df`` (write to a temporary file, then rename)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    df.to_parquet(temp, index=False)
    os.replace(temp, path)


def read_parquet(path: Path, producer: str) -> pd.DataFrame:
    if not path.is_file():
        raise BatchError(f"{path} does not exist. Run {producer} for this date first.")
    return pd.read_parquet(path)


def load_raw(cfg: Config, raw: pd.DataFrame | None) -> pd.DataFrame:
    """The transactions to work on: ``raw`` if given, else the configured data source.

    With ``SIMULATE_DRIFT=true`` the last days of the test period are changed on purpose and
    marked in a ``simulated`` column (``riskplat.drift.simulate``). Data that already has the
    column is not changed again.
    """
    table = load_transactions(cfg) if raw is None else raw
    return inject_from_config(table, cfg)


def write_simulation_marker(cfg: Config, score_date: date | str, rows: pd.DataFrame) -> bool:
    """Record whether the date's transactions contain simulated drift; return that flag.

    Always rewritten, so a rerun with ``SIMULATE_DRIFT=false`` clears an old marker. The drift
    monitor copies this flag into ``drift_daily.simulated``.
    """
    simulated_rows = int(rows[SIMULATED_COLUMN].sum()) if SIMULATED_COLUMN in rows.columns else 0
    marker = {
        "simulated": simulated_rows > 0,
        "simulated_rows": simulated_rows,
        "note": "simulated drift injected by riskplat.drift.simulate, not a change in the data",
    }
    path = simulation_path(cfg, score_date)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(marker, indent=2) + "\n", encoding="utf-8")
    os.replace(temp, path)
    return bool(marker["simulated"])


def _day_bounds(score_date: date, cfg: Config) -> tuple[int, int]:
    """``TransactionDT`` range ``[start, end)`` of a date."""
    day = day_index_for_date(score_date, cfg.start_date)
    return day * SECONDS_PER_DAY, (day + 1) * SECONDS_PER_DAY


def day_transactions(
    score_date: date | str, cfg: Config, raw: pd.DataFrame | None = None
) -> pd.DataFrame:
    """Raw transactions of one date, sorted by time then id.

    Raises ``NoDataError`` (naming the date and the available range) if there are none.
    """
    day = as_date(score_date)
    table = load_raw(cfg, raw)
    start, end = _day_bounds(day, cfg)
    dt = table[schema.TIME_COLUMN]
    rows = table[(dt >= start) & (dt < end)]
    if rows.empty:
        first = cfg.start_date + timedelta(days=int(dt.min() // SECONDS_PER_DAY))
        last = cfg.start_date + timedelta(days=int(dt.max() // SECONDS_PER_DAY))
        raise NoDataError(
            f"No transactions for {day} (day_index {start // SECONDS_PER_DAY}). "
            f"The {cfg.data_source} data covers {first} to {last}."
        )
    return rows.sort_values([schema.TIME_COLUMN, schema.ID_COLUMN], kind="stable")


def build_features(score_date: date | str, cfg: Config, raw: pd.DataFrame | None = None) -> Path:
    """Compute the features of one date and write ``features.parquet``. Returns its path."""
    day = as_date(score_date)
    table = load_raw(cfg, raw)
    rows = day_transactions(day, cfg, table)
    start, end = _day_bounds(day, cfg)
    dt = table[schema.TIME_COLUMN]
    # Earlier days inside the longest feature window, so day-boundary history is complete.
    context = table[(dt >= start - MEAN_WINDOW_SECONDS) & (dt < end)]
    features = compute_features(context).loc[rows.index]
    out = features[["card_uid", *MODEL_FEATURES]].copy()
    out.insert(0, schema.ID_COLUMN, rows[schema.ID_COLUMN].to_numpy())
    out.insert(0, "score_date", day)
    out = out.reset_index(drop=True)
    path = features_path(cfg, day)
    write_parquet(out, path)
    simulated = write_simulation_marker(cfg, day, rows)
    logger.info(
        "batch_features_built date=%s rows=%d simulated=%s path=%s", day, len(out), simulated, path
    )
    return path


def _load_bundle(cfg: Config) -> ModelBundle:
    version = get_current(cfg.models_dir)
    bundle = load_model(version, cfg.models_dir)
    trained_on = bundle.metadata.get("data_source")
    if trained_on != cfg.data_source:
        raise BatchError(
            f"Model {version} was trained on {trained_on!r} data but DATA_SOURCE is "
            f"{cfg.data_source!r}. Run `make train` with the same data source."
        )
    return bundle


def batch_predict(score_date: date | str, cfg: Config) -> Path:
    """Score ``features.parquet`` with the model in ``models/CURRENT``; write predictions."""
    day = as_date(score_date)
    features = read_parquet(features_path(cfg, day), "build_features")
    if features.empty:
        raise BatchError(f"{features_path(cfg, day)} has no rows")
    bundle = _load_bundle(cfg)
    threshold = float(bundle.metadata["threshold"])
    scores = bundle.score(features)
    out = pd.DataFrame(
        {
            "score_date": features["score_date"].to_numpy(),
            schema.ID_COLUMN: features[schema.ID_COLUMN].to_numpy(),
            "score": scores,
            "decision": np.where(scores >= threshold, DECISION_BLOCK, DECISION_ALLOW),
            "model_version": bundle.version,
            "threshold": threshold,
            "scored_at": np.datetime64(scored_at_for(day), "us"),
        }
    )
    path = predictions_path(cfg, day)
    write_parquet(out, path)
    logger.info(
        "batch_predicted date=%s rows=%d model=%s threshold=%.4f blocked=%d",
        day,
        len(out),
        bundle.version,
        threshold,
        int((out["decision"] == DECISION_BLOCK).sum()),
    )
    return path


def publish_to_warehouse(
    score_date: date | str, cfg: Config, warehouse: Warehouse | None = None
) -> dict[str, int]:
    """Replace the date's partitions of ``features_daily`` and ``predictions_daily``.

    Returns the row count written per table.
    """
    day = as_date(score_date)
    features = read_parquet(features_path(cfg, day), "build_features")
    predictions = read_parquet(predictions_path(cfg, day), "batch_predict")
    wh = get_warehouse(cfg) if warehouse is None else warehouse
    counts = {
        FEATURES_TABLE: wh.write_partition(FEATURES_TABLE, day, features),
        PREDICTIONS_TABLE: wh.write_partition(PREDICTIONS_TABLE, day, predictions),
    }
    logger.info(
        "batch_published date=%s backend=%s features_rows=%d predictions_rows=%d",
        day,
        cfg.warehouse_backend,
        counts[FEATURES_TABLE],
        counts[PREDICTIONS_TABLE],
    )
    return counts


def _prediction_problems(preds: pd.DataFrame, expected_ids: set[int], source: str) -> list[str]:
    """Everything wrong with a predictions table, as readable messages."""
    problems: list[str] = []
    columns = PREDICTIONS_DAILY.column_names
    missing_columns = [c for c in columns if c not in preds.columns]
    if missing_columns:
        return [f"{source}: missing columns {missing_columns}"]
    if len(preds) != len(expected_ids):
        problems.append(f"{source}: {len(preds)} rows but {len(expected_ids)} input transactions")
    ids = preds[schema.ID_COLUMN]
    if ids.duplicated().any():
        problems.append(f"{source}: {int(ids.duplicated().sum())} duplicate TransactionIDs")
    absent = expected_ids - set(ids.tolist())
    if absent:
        problems.append(f"{source}: {len(absent)} input transactions have no prediction")
    unknown = set(ids.tolist()) - expected_ids
    if unknown:
        problems.append(f"{source}: {len(unknown)} predictions for unknown transactions")
    score = pd.to_numeric(preds["score"], errors="coerce")
    null_scores = int(score.isna().sum())
    if null_scores:
        problems.append(f"{source}: {null_scores} null scores")
    out_of_range = int(((score < 0) | (score > 1)).sum())
    if out_of_range:
        problems.append(f"{source}: {out_of_range} scores outside [0, 1]")
    if preds["threshold"].isna().any():
        problems.append(f"{source}: null threshold")
    else:
        expected = np.where(score >= preds["threshold"], DECISION_BLOCK, DECISION_ALLOW)
        mismatch = int(((preds["decision"].to_numpy() != expected) & score.notna()).sum())
        if mismatch:
            problems.append(f"{source}: {mismatch} decisions do not match the threshold")
    if preds["model_version"].nunique() > 1:
        problems.append(f"{source}: more than one model_version in one partition")
    return problems


def quality_check(
    score_date: date | str,
    cfg: Config,
    raw: pd.DataFrame | None = None,
    warehouse: Warehouse | None = None,
) -> dict[str, Any]:
    """Check the intermediate files and the published partitions of one date.

    Checks: row count > 0 and equal to the number of input transactions of the date, every input
    transaction scored once, scores not null and inside [0, 1], decisions consistent with the
    threshold. Returns a small summary; raises ``QualityError`` listing every problem.
    """
    day = as_date(score_date)
    inputs = day_transactions(day, cfg, raw)
    expected_ids = set(inputs[schema.ID_COLUMN].tolist())
    wh = get_warehouse(cfg) if warehouse is None else warehouse
    problems: list[str] = []

    file_preds = read_parquet(predictions_path(cfg, day), "batch_predict")
    problems += _prediction_problems(file_preds, expected_ids, "predictions.parquet")

    published = pd.DataFrame()
    if wh.partition_exists(PREDICTIONS_TABLE, day):
        published = wh.read_sql(
            f"SELECT * FROM {PREDICTIONS_TABLE} WHERE score_date = $day", {"day": day}
        )
        problems += _prediction_problems(published, expected_ids, PREDICTIONS_TABLE)
    else:
        problems.append(f"{PREDICTIONS_TABLE}: no partition for {day} (was it published?)")

    if wh.partition_exists(FEATURES_TABLE, day):
        published_features = wh.read_sql(
            f"SELECT TransactionID FROM {FEATURES_TABLE} WHERE score_date = $day", {"day": day}
        )
        if len(published_features) != len(expected_ids):
            problems.append(
                f"{FEATURES_TABLE}: {len(published_features)} rows but "
                f"{len(expected_ids)} input transactions"
            )
    else:
        problems.append(f"{FEATURES_TABLE}: no partition for {day} (was it published?)")
    if problems:
        logger.error("batch_quality_failed date=%s problems=%d", day, len(problems))
        raise QualityError(f"Quality check failed for {day}:\n  - " + "\n  - ".join(problems))
    summary = {
        "score_date": day.isoformat(),
        "rows": len(expected_ids),
        "blocked": int((published["decision"] == DECISION_BLOCK).sum()),
        "model_version": str(published["model_version"].iloc[0]),
    }
    logger.info(
        "batch_quality_ok date=%s rows=%d blocked=%d model=%s",
        day,
        summary["rows"],
        summary["blocked"],
        summary["model_version"],
    )
    return summary
