"""Simulated drift: change the transactions of the last days on purpose, to prove detection.

``inject`` scales ``TransactionAmt`` and moves part of the ``ProductCD`` mix into the rarest
product for every transaction of the last ``last_n_days`` days, and marks those rows in a boolean
``simulated`` column. The batch path calls ``inject_from_config`` when ``SIMULATE_DRIFT=true``
(``drift.simulate``); training never does. Everything downstream says "simulated": the batch chain
writes ``simulation.json`` next to its files, and ``drift_daily.simulated`` and the Markdown
reports carry the label.

The change is deterministic (no random numbers): the rows whose product changes are chosen by a
hash of ``TransactionID``. Labels (``isFraud``) are never touched.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from riskplat.calendar import SECONDS_PER_DAY
from riskplat.config import Config
from riskplat.data import schema

logger = logging.getLogger(__name__)

SIMULATED_COLUMN = "simulated"
PRODUCT_COLUMN = "ProductCD"
AMOUNT_COLUMN = "TransactionAmt"
# Share of the affected transactions that move to the rarest product.
PRODUCT_SHIFT_FRACTION = 0.5
HASH_MULTIPLIER = 2_654_435_761  # Knuth's multiplicative hash, 32 bit
HASH_RANGE = 2**32


def _hash_fraction(ids: pd.Series) -> np.ndarray:
    """A stable number in [0, 1) for each transaction id."""
    mixed = (ids.to_numpy(dtype="uint64") * np.uint64(HASH_MULTIPLIER)) % np.uint64(HASH_RANGE)
    return mixed.astype("float64") / HASH_RANGE


def _rarest_product(products: pd.Series) -> str:
    """Least frequent product (ties: first in alphabetical order), so the choice is stable."""
    counts = products.dropna().astype(str).value_counts()
    ordered = sorted(counts.items(), key=lambda item: (item[1], item[0]))
    return ordered[0][0]


def inject(
    df: pd.DataFrame,
    last_n_days: int = 7,
    amt_factor: float = 3.0,
    product_shift: bool = True,
    end_day: int | None = None,
) -> pd.DataFrame:
    """Return a copy of ``df`` with simulated drift in the last ``last_n_days`` days.

    Args:
        df: raw transactions (schema column names).
        last_n_days: number of days, counted back from ``end_day`` (inclusive).
        amt_factor: multiplier of ``TransactionAmt`` for those days.
        product_shift: also move ``PRODUCT_SHIFT_FRACTION`` of those rows to the rarest product.
        end_day: last day_index of the window. Default: the last day in ``df``.

    The new boolean column ``simulated`` is true for every transaction in the window. If ``df``
    already has that column it was injected before and is returned unchanged, so applying the
    function twice never compounds the change.
    """
    if SIMULATED_COLUMN in df.columns:
        return df
    if last_n_days < 1:
        raise ValueError(f"last_n_days must be at least 1, got {last_n_days}")
    if amt_factor <= 0:
        raise ValueError(f"amt_factor must be positive, got {amt_factor}")
    day = df[schema.TIME_COLUMN] // SECONDS_PER_DAY
    last = int(day.max()) if end_day is None else end_day
    affected = ((day > last - last_n_days) & (day <= last)).to_numpy()

    out = df.copy()
    out[SIMULATED_COLUMN] = affected
    out.loc[affected, AMOUNT_COLUMN] = df.loc[affected, AMOUNT_COLUMN] * amt_factor
    if product_shift and affected.any():
        target = _rarest_product(df.loc[~affected, PRODUCT_COLUMN])
        moved = affected & (_hash_fraction(df[schema.ID_COLUMN]) < PRODUCT_SHIFT_FRACTION)
        out.loc[moved, PRODUCT_COLUMN] = target
    logger.info(
        "drift_simulated rows=%d days=%d amt_factor=%g product_shift=%s end_day=%d",
        int(affected.sum()),
        last_n_days,
        amt_factor,
        product_shift,
        last,
    )
    return out


def inject_from_config(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """``inject`` with the ``drift`` settings, ending at the last test day; no-op when off."""
    if not cfg.drift.simulate:
        return df
    return inject(
        df,
        last_n_days=cfg.drift.simulate_last_days,
        amt_factor=cfg.drift.simulate_amount_factor,
        end_day=cfg.splits.test_end,
    )
