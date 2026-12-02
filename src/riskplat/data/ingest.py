"""Load and validate raw transactions (synthetic parquet or real IEEE-CIS CSV files).

Real data: ``train_transaction.csv`` is left-joined with ``train_identity.csv`` on
``TransactionID``. Only schema columns are kept. ``TransactionDT`` is shifted by a whole number
of days so the first day is day 0 (decision D24); the shift is stored in
``df.attrs["day_offset_seconds"]`` and logged.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from riskplat.config import Config, ConfigError, load_config
from riskplat.data import schema
from riskplat.data.synthetic import OUTPUT_FILENAME, generate, write_parquet

logger = logging.getLogger(__name__)

SECONDS_PER_DAY = 86_400
TRANSACTION_FILE = "train_transaction.csv"
IDENTITY_FILE = "train_identity.csv"
IDENTITY_SCHEMA_COLUMNS = ["DeviceType"]
TRANSACTION_SCHEMA_COLUMNS = [c for c in schema.RAW_COLUMNS if c not in IDENTITY_SCHEMA_COLUMNS]
MANUAL_STEPS_HINT = (
    "See docs/SETUP.md (M2) to download the IEEE-CIS files into data/raw/, "
    "or set DATA_SOURCE=synthetic."
)


class DataError(Exception):
    """Raised when input data is missing or invalid. The message says how to fix it."""


def _normalize_column(name: str) -> str:
    return name.strip().replace("-", "_")


def _read_csv(path: Path, wanted: list[str]) -> pd.DataFrame:
    if not path.is_file():
        raise DataError(f"Missing file: {path}. {MANUAL_STEPS_HINT}")
    wanted_set = set(wanted)
    try:
        df = pd.read_csv(path, usecols=lambda name: _normalize_column(name) in wanted_set)
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise DataError(f"Cannot read {path}: {exc}") from exc
    df.columns = [_normalize_column(c) for c in df.columns]
    missing = [c for c in wanted if c not in df.columns]
    if missing:
        raise DataError(f"{path.name} is missing required columns: {missing}. {MANUAL_STEPS_HINT}")
    return df


def _load_real(cfg: Config) -> pd.DataFrame:
    transactions = _read_csv(cfg.raw_dir / TRANSACTION_FILE, TRANSACTION_SCHEMA_COLUMNS)
    identity = _read_csv(
        cfg.raw_dir / IDENTITY_FILE, [schema.ID_COLUMN, *IDENTITY_SCHEMA_COLUMNS]
    ).drop_duplicates(schema.ID_COLUMN)
    df = transactions.merge(identity, on=schema.ID_COLUMN, how="left")
    df = validate_transactions(df)

    offset = int(df[schema.TIME_COLUMN].min() // SECONDS_PER_DAY) * SECONDS_PER_DAY
    df[schema.TIME_COLUMN] = df[schema.TIME_COLUMN] - offset
    df.attrs["day_offset_seconds"] = offset
    logger.info("real_data_day_shift offset_seconds=%d offset_days=%d", offset, offset // 86_400)
    return df


def _load_synthetic(cfg: Config) -> pd.DataFrame:
    path = cfg.synthetic_dir / OUTPUT_FILENAME
    if path.is_file():
        df = pd.read_parquet(path)
    else:
        logger.info("synthetic_data_missing path=%s action=generate", path)
        df = generate()
        write_parquet(df, path)
    df = validate_transactions(df)
    df.attrs["day_offset_seconds"] = 0
    return df


def validate_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Check the raw schema and return a copy with schema dtypes and column order.

    Raises ``DataError`` for missing columns, values that cannot be converted to the schema
    dtype, negative ``TransactionDT``, labels outside {0, 1}, or an empty table.
    """
    missing = [c for c in schema.RAW_COLUMNS if c not in df.columns]
    if missing:
        raise DataError(f"Missing required columns: {missing}")
    if df.empty:
        raise DataError("The transaction table has no rows")

    out = df[schema.RAW_COLUMNS].copy()
    for column, dtype in schema.DTYPES.items():
        try:
            if dtype == "str":
                out[column] = out[column].astype("str")
            else:
                out[column] = pd.to_numeric(out[column], errors="raise").astype(dtype)
        except (ValueError, TypeError) as exc:
            raise DataError(f"Column {column} cannot be converted to {dtype}: {exc}") from exc

    if (out[schema.TIME_COLUMN] < 0).any():
        raise DataError(f"{schema.TIME_COLUMN} must be non-negative")
    bad_labels = sorted(set(out[schema.LABEL_COLUMN].unique()) - {0, 1})
    if bad_labels:
        raise DataError(f"{schema.LABEL_COLUMN} must be 0 or 1, found {bad_labels}")
    return out


def load_transactions(cfg: Config) -> pd.DataFrame:
    """Load transactions for ``cfg.data_source`` with the raw schema.

    Raises ``DataError`` with an actionable message for missing files or bad content.
    """
    if cfg.data_source == "synthetic":
        return _load_synthetic(cfg)
    return _load_real(cfg)


def summarize(df: pd.DataFrame, cfg: Config) -> dict[str, object]:
    """Row count, fraud rate and day range of a loaded table."""
    days = df[schema.TIME_COLUMN] // SECONDS_PER_DAY
    return {
        "rows": len(df),
        "fraud_rate": float(df[schema.LABEL_COLUMN].mean()),
        "day_min": int(days.min()),
        "day_max": int(days.max()),
        "source": cfg.data_source,
    }


def check_day_range(df: pd.DataFrame, cfg: Config) -> None:
    """Fail unless the data spans exactly the configured days (train_start to test_end)."""
    days = df[schema.TIME_COLUMN] // SECONDS_PER_DAY
    expected = (cfg.splits.train_start, cfg.splits.test_end)
    found = (int(days.min()), int(days.max()))
    if found != expected:
        raise DataError(
            f"Day range is {found[0]}-{found[1]} but the configured splits cover "
            f"{expected[0]}-{expected[1]}. For real data the first day is shifted to day 0 "
            "(decision D24); check that the files are the full IEEE-CIS train set."
        )


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Check the configured transaction data.").parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    try:
        cfg = load_config()
        df = load_transactions(cfg)
        summary = summarize(df, cfg)
        logger.info(
            "data_check rows=%d fraud_rate=%.4f day_min=%d day_max=%d source=%s",
            summary["rows"],
            summary["fraud_rate"],
            summary["day_min"],
            summary["day_max"],
            summary["source"],
        )
        check_day_range(df, cfg)
    except (DataError, ConfigError) as exc:
        logger.error("data_check_failed reason=%s", exc)
        return 1
    logger.info("data_check_ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
