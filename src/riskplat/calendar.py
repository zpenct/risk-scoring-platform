"""Mapping between ``TransactionDT`` (seconds offset), ``day_index`` and synthetic dates.

The IEEE-CIS dataset has no real dates. ``day_index = TransactionDT // 86400`` and
``date = start_date + day_index days``, where ``start_date`` comes from the config. The calendar
is synthetic and is stated as such in all reports.

Scalar functions take plain numbers and dates. The ``*_series`` variants take pandas Series
and return Series with the same index.
"""

from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from riskplat.config import Config

SECONDS_PER_DAY = 86_400

Split = str  # "train" | "val" | "test"


def day_index(transaction_dt: float) -> int:
    """Return the day number (0-based) of a ``TransactionDT`` value."""
    if transaction_dt < 0:
        raise ValueError(f"TransactionDT must be non-negative, got {transaction_dt}")
    return int(transaction_dt // SECONDS_PER_DAY)


def date_for_day_index(i: int, start_date: date) -> date:
    """Return the calendar date for a ``day_index``."""
    return start_date + timedelta(days=int(i))


def day_index_for_date(d: date, start_date: date) -> int:
    """Return the ``day_index`` for a calendar date (inverse of ``date_for_day_index``)."""
    return (d - start_date).days


def to_date(transaction_dt: float, start_date: date) -> date:
    """Return the calendar date of a ``TransactionDT`` value."""
    return date_for_day_index(day_index(transaction_dt), start_date)


def split_for_day(day: int, cfg: Config) -> Split:
    """Return ``"train"``, ``"val"`` or ``"test"`` for a ``day_index``.

    Boundaries come from ``cfg.splits``. Raises ``ValueError`` for days outside all splits.
    """
    s = cfg.splits
    if s.train_start <= day <= s.train_end:
        return "train"
    if s.val_start <= day <= s.val_end:
        return "val"
    if s.test_start <= day <= s.test_end:
        return "test"
    raise ValueError(
        f"day_index {day} is outside the configured splits ({s.train_start}-{s.test_end})"
    )


# Vectorized variants


def day_index_series(transaction_dt: pd.Series) -> pd.Series:
    """Vectorized ``day_index``. Returns an int64 Series."""
    if transaction_dt.isna().any():
        raise ValueError("TransactionDT contains missing values")
    if (transaction_dt < 0).any():
        raise ValueError("TransactionDT must be non-negative")
    return (transaction_dt // SECONDS_PER_DAY).astype("int64")


def date_for_day_index_series(days: pd.Series, start_date: date) -> pd.Series:
    """Vectorized ``date_for_day_index``. Returns a Series of ``datetime.date`` objects."""
    stamps = pd.Timestamp(start_date) + pd.to_timedelta(days.astype("int64"), unit="D")
    return stamps.dt.date


def day_index_for_date_series(dates: pd.Series, start_date: date) -> pd.Series:
    """Vectorized ``day_index_for_date``. Accepts date or datetime values. Returns int64."""
    stamps = pd.to_datetime(dates).dt.normalize()
    return (stamps - pd.Timestamp(start_date)).dt.days.astype("int64")


def to_date_series(transaction_dt: pd.Series, start_date: date) -> pd.Series:
    """Vectorized ``to_date``. Returns a Series of ``datetime.date`` objects."""
    return date_for_day_index_series(day_index_series(transaction_dt), start_date)


def split_for_day_series(days: pd.Series, cfg: Config) -> pd.Series:
    """Vectorized ``split_for_day``. Raises ``ValueError`` if any day is outside all splits."""
    s = cfg.splits
    in_train = days.between(s.train_start, s.train_end)
    in_val = days.between(s.val_start, s.val_end)
    in_test = days.between(s.test_start, s.test_end)
    outside = ~(in_train | in_val | in_test)
    if outside.any():
        bad = sorted(days[outside].unique().tolist())[:5]
        raise ValueError(
            f"day_index values outside the configured splits ({s.train_start}-{s.test_end}): {bad}"
        )
    labels = np.select([in_train, in_val, in_test], ["train", "val", "test"], default="")
    return pd.Series(labels, index=days.index, name=days.name)
