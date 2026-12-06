"""Daily drift monitor: PSI of one scored day against the current model's training reference.

Chain (the tasks of the ``drift_monitor`` DAG): ``compute_psi`` -> ``publish_drift``.

* ``compute_psi`` reads ``features.parquet`` and ``predictions.parquet`` of the date (written by
  the batch chain), compares each monitored feature and the score with
  ``models/<CURRENT>/reference_stats.json`` and writes ``drift.parquet`` next to them.
* ``publish_drift`` replaces the date's partition of ``drift_daily`` (idempotent).

``simulated`` is true when the batch chain recorded that it injected simulated drift into that
date (``tasks.read_simulated``). The label comes from what was done to the data, not from the
current configuration.

CLI (``make drift``): every date that has both files, then ``reports/drift/drift_summary.md``.

    python -m riskplat.drift.monitor [--date YYYY-MM-DD]
"""

from __future__ import annotations

import argparse
import logging
import os
from datetime import date
from pathlib import Path

import pandas as pd

from riskplat.batch import tasks
from riskplat.config import Config, ConfigError, load_config
from riskplat.data.ingest import DataError
from riskplat.drift import psi
from riskplat.models.registry import RegistryError, get_current, read_reference_stats
from riskplat.warehouse import Warehouse, WarehouseError, get_warehouse
from riskplat.warehouse.base import DRIFT_DAILY

logger = logging.getLogger(__name__)

DRIFT_FILE = "drift.parquet"
DRIFT_TABLE = DRIFT_DAILY.name
REPORT_DIR = "drift"
REPORT_FILE = "drift_summary.md"
STATUS_ORDER = {psi.STATUS_OK: 0, psi.STATUS_WARN: 1, psi.STATUS_CRITICAL: 2}
SIMULATED_NOTICE = (
    "**SIMULATED DRIFT.** Rows marked `simulated = true` come from drift that "
    "`riskplat.drift.simulate` injected into the transactions on purpose (amounts scaled, product "
    "mix shifted) to prove detection. They are not real changes in the data."
)


class DriftError(Exception):
    """Raised when drift cannot be computed (missing inputs, model and reference do not match)."""


def drift_path(cfg: Config, score_date: date | str) -> Path:
    return tasks.partition_dir(cfg, score_date) / DRIFT_FILE


def _reference_for(predictions: pd.DataFrame, cfg: Config) -> tuple[str, dict]:
    """Reference statistics of the current model; fail if the day was scored by another one."""
    try:
        current = get_current(cfg.models_dir)
        reference = read_reference_stats(current, cfg.models_dir)
    except RegistryError as exc:
        raise DriftError(str(exc)) from exc
    scored_by = sorted(predictions["model_version"].unique())
    if scored_by != [current]:
        raise DriftError(
            f"Predictions were made by {scored_by} but CURRENT is {current}. The score "
            f"distribution is only comparable with the reference of the model that made it: "
            f"re-run the batch scoring for this date first."
        )
    trained_on = reference.get("data_source")
    if trained_on != cfg.data_source:
        raise DriftError(
            f"The reference of {current} was built on {trained_on!r} data but DATA_SOURCE is "
            f"{cfg.data_source!r}. Run `make train` with the same data source."
        )
    return current, reference


def compute_psi(score_date: date | str, cfg: Config) -> Path:
    """PSI per monitored feature and for the score of one date; write ``drift.parquet``."""
    day = tasks.as_date(score_date)
    try:
        features = tasks.read_parquet(tasks.features_path(cfg, day), "build_features")
        predictions = tasks.read_parquet(tasks.predictions_path(cfg, day), "batch_predict")
    except tasks.BatchError as exc:
        raise DriftError(str(exc)) from exc
    if features.empty or len(features) != len(predictions):
        raise DriftError(
            f"{day}: {len(features)} feature rows but {len(predictions)} predictions; "
            f"re-run the batch scoring for this date"
        )
    if not features["TransactionID"].equals(predictions["TransactionID"]):
        raise DriftError(f"{day}: features and predictions are not in the same order")
    version, reference = _reference_for(predictions, cfg)
    simulated = tasks.read_simulated(cfg, day)

    rows = []
    for name, series in psi.monitored_series(features, predictions["score"]).items():
        value = psi.compute_psi(reference["features"][name], series)
        rows.append(
            {
                "score_date": day,
                "feature": name,
                "psi": value,
                "status": psi.status_for(value, cfg.drift),
                "simulated": simulated,
            }
        )
    out = pd.DataFrame(rows)
    path = drift_path(cfg, day)
    tasks.write_parquet(out, path)
    worst = max(out["status"], key=STATUS_ORDER.__getitem__)
    logger.info(
        "drift_computed date=%s model=%s simulated=%s worst=%s max_psi=%.4f",
        day,
        version,
        simulated,
        worst,
        out["psi"].max(),
    )
    return path


def publish_drift(score_date: date | str, cfg: Config, warehouse: Warehouse | None = None) -> int:
    """Replace the date's partition of ``drift_daily``; return the row count."""
    day = tasks.as_date(score_date)
    try:
        rows = tasks.read_parquet(drift_path(cfg, day), "compute_psi")
    except tasks.BatchError as exc:
        raise DriftError(str(exc)) from exc
    wh = get_warehouse(cfg) if warehouse is None else warehouse
    count = wh.write_partition(DRIFT_TABLE, day, rows)
    logger.info("drift_published date=%s backend=%s rows=%d", day, cfg.warehouse_backend, count)
    return count


def run(score_date: date | str, cfg: Config, warehouse: Warehouse | None = None) -> pd.DataFrame:
    """``compute_psi`` then ``publish_drift`` for one date. Safe to run twice."""
    day = tasks.as_date(score_date)
    path = compute_psi(day, cfg)
    publish_drift(day, cfg, warehouse)
    return pd.read_parquet(path)


def scored_dates(cfg: Config) -> list[date]:
    """Dates that have both ``features.parquet`` and ``predictions.parquet``, oldest first."""
    if not cfg.processed_dir.is_dir():
        return []
    found = []
    for folder in sorted(cfg.processed_dir.glob("date=*")):
        day = date.fromisoformat(folder.name.removeprefix("date="))
        if (folder / tasks.FEATURES_FILE).is_file() and (folder / tasks.PREDICTIONS_FILE).is_file():
            found.append(day)
    return found


def read_drift(wh: Warehouse) -> pd.DataFrame:
    """Every row of ``drift_daily``, ``score_date`` as ``datetime.date``."""
    rows = wh.read_sql(
        f"SELECT score_date, feature, psi, status, simulated FROM {DRIFT_TABLE} "
        "ORDER BY score_date, feature"
    )
    rows["score_date"] = pd.to_datetime(rows["score_date"]).dt.date
    return rows


def render_report(drift: pd.DataFrame, cfg: Config, current: str | None) -> str:
    """Markdown summary: one row per date, PSI per feature, worst status, simulated label."""
    lines = ["# Drift summary", ""]
    if drift.empty:
        return "\n".join([*lines, "No drift rows yet. Run `make drift` after scoring.", ""])
    simulated_any = bool(drift["simulated"].any())
    if simulated_any:
        lines += [f"> {SIMULATED_NOTICE}", ""]
    lines += [
        f"- Model: `{current}`. Reference: its training split ({cfg.data_source} data).",
        f"- Thresholds: ok < {cfg.drift.warn_threshold}, warn up to "
        f"{cfg.drift.critical_threshold}, critical above.",
        f"- Dates: {drift['score_date'].min()} to {drift['score_date'].max()} "
        f"({drift['score_date'].nunique()} days).",
        "",
    ]
    features = [*psi.MONITORED_FEATURES, psi.SCORE_FEATURE]
    lines += [
        "| date | simulated | worst | " + " | ".join(features) + " |",
        "|---|---|---|" + "---|" * len(features),
    ]
    for day, group in drift.groupby("score_date", sort=True):
        by_feature = group.set_index("feature")
        worst = max(group["status"], key=STATUS_ORDER.__getitem__)
        cells = []
        for name in features:
            if name not in by_feature.index:
                cells.append("")
                continue
            row = by_feature.loc[name]
            mark = "" if row["status"] == psi.STATUS_OK else f" {row['status']}"
            cells.append(f"{row['psi']:.3f}{mark}")
        label = "SIMULATED" if bool(group["simulated"].any()) else "no"
        lines.append(f"| {day} | {label} | {worst} | " + " | ".join(cells) + " |")
    counts = drift["status"].value_counts()
    lines += [
        "",
        "Rows by status: "
        + ", ".join(f"{name} {int(counts.get(name, 0))}" for name in STATUS_ORDER),
        "",
    ]
    return "\n".join(lines)


def write_report(cfg: Config, warehouse: Warehouse | None = None) -> Path:
    wh = get_warehouse(cfg) if warehouse is None else warehouse
    try:
        current = get_current(cfg.models_dir)
    except RegistryError:
        current = None
    path = cfg.reports_dir / REPORT_DIR / REPORT_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(render_report(read_drift(wh), cfg, current), encoding="utf-8")
    os.replace(temp, path)
    logger.info("drift_report_written path=%s", path)
    return path


def run_all(
    cfg: Config, dates: list[date] | None = None, warehouse: Warehouse | None = None
) -> dict[date, str]:
    """Run the monitor for ``dates`` (default: every scored date). Returns failures by date."""
    wh = get_warehouse(cfg) if warehouse is None else warehouse
    failed: dict[date, str] = {}
    for day in scored_dates(cfg) if dates is None else dates:
        try:
            run(day, cfg, wh)
        except (DriftError, tasks.BatchError) as exc:
            logger.error("drift_date_failed date=%s reason=%s", day, exc)
            failed[day] = str(exc)
    return failed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compute daily drift for scored dates.")
    parser.add_argument("--date", help="one date, YYYY-MM-DD (default: every scored date)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    try:
        cfg = load_config()
        wh = get_warehouse(cfg)
        dates = [tasks.as_date(args.date)] if args.date else scored_dates(cfg)
        if not dates:
            logger.error("drift_no_scored_dates hint=run `make backfill` first")
            return 1
        failed = run_all(cfg, dates, wh)
        write_report(cfg, wh)
    except (tasks.BatchError, DataError, ConfigError, RegistryError, WarehouseError) as exc:
        logger.error("drift_failed reason=%s", exc)
        return 1
    logger.info("drift_done dates=%d failed=%d", len(dates), len(failed))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
