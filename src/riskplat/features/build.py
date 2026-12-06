"""Single feature code path for training, batch scoring and online scoring.

Derived features (docs/ARCHITECTURE.md section 4.2) use only events of the same card that are
strictly earlier than the transaction (``ts < t``), so ties in time never leak into each other
and the result does not depend on row order.

* ``txn_count_24h``: earlier events of the card with ``t - 86400 <= ts < t``.
* ``amt_ratio_to_card_mean``: amount divided by the mean amount of the card's earlier events
  within ``MEAN_WINDOW_SECONDS`` (1.0 if there are none).
* ``hour_of_day``: ``(TransactionDT // 3600) % 24``.

Batch mode (``history=None``) takes the events from ``df`` itself. Online mode takes them from
``history``. Both modes call the same ``window_features`` function, so the values are identical
for the same events (decision D25 explains the mean window).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np
import pandas as pd

from riskplat.data import schema

COUNT_WINDOW_SECONDS = 86_400
# Online history only needs this much per card (decision D25); batch uses the same window so
# both paths give the same values.
MEAN_WINDOW_SECONDS = 30 * 86_400
SECONDS_PER_HOUR = 3_600
HOURS_PER_DAY = 24

CARD_UID_COLUMNS = ["card1", "card2", "card4", "addr1"]
DERIVED_FEATURES = ["txn_count_24h", "amt_ratio_to_card_mean", "hour_of_day"]

_feature_columns = set(schema.CATEGORICAL_COLUMNS) | set(schema.NUMERIC_COLUMNS)
RAW_FEATURES: list[str] = [c for c in schema.RAW_COLUMNS if c in _feature_columns]
MODEL_FEATURES: list[str] = RAW_FEATURES + DERIVED_FEATURES

# Reduced feature set of the previous model (v1): no per-card history features.
V1_FEATURES: list[str] = [
    "TransactionAmt",
    "ProductCD",
    "card4",
    "card6",
    "P_emaildomain",
    "R_emaildomain",
    "C1",
    "C2",
    "C13",
    "C14",
    "D1",
    "hour_of_day",
]

REQUIRED_COLUMNS: list[str] = [schema.TIME_COLUMN, *RAW_FEATURES]

History = Mapping[str, Sequence[tuple[float, float]]]


def _format_part(value: object) -> str:
    """Canonical text of one card_uid component; missing values become an empty string."""
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, str):
        return value
    number = float(value)  # type: ignore[arg-type]
    return str(int(number)) if number.is_integer() else repr(number)


def card_uid_of(*parts: object) -> str:
    """The card id from the values of ``CARD_UID_COLUMNS`` (in that order) of one transaction.

    The single definition of the id: ``make_card_uid`` applies it to every row, and the API calls
    it directly (the card id is needed for routing before any DataFrame is built).
    """
    return "_".join(map(_format_part, parts))


def make_card_uid(df: pd.DataFrame) -> pd.Series:
    """``card1_card2_card4_addr1`` with canonical number formatting (``361.0`` -> ``361``)."""
    # Plain Python lists: about 8 times faster than Series.map for the one-row frames of the API,
    # and as fast for whole tables.
    columns = [df[column].tolist() for column in CARD_UID_COLUMNS]
    uid = [card_uid_of(*parts) for parts in zip(*columns, strict=True)]
    return pd.Series(uid, index=df.index, dtype="str")


def window_features(
    event_ts: np.ndarray, event_amt: np.ndarray, t: float
) -> tuple[int, float | None]:
    """History features at time ``t`` from one card's events (sorted by timestamp).

    Returns ``(txn_count_24h, mean_amount)``. ``mean_amount`` is ``None`` without earlier
    events in the mean window. Only events with ``ts < t`` are used.
    """
    before = int(np.searchsorted(event_ts, t, side="left"))
    count_start = int(np.searchsorted(event_ts, t - COUNT_WINDOW_SECONDS, side="left"))
    mean_start = int(np.searchsorted(event_ts, t - MEAN_WINDOW_SECONDS, side="left"))
    n_mean = before - mean_start
    mean = math.fsum(event_amt[mean_start:before]) / n_mean if n_mean > 0 else None
    return before - count_start, mean


def _ratio(amount: float, mean: float | None) -> float:
    if mean is None or mean <= 0:
        return 1.0
    return amount / mean


def _batch_history_features(
    uid: pd.Series, dt: np.ndarray, amount: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    count = np.zeros(len(uid), dtype="int64")
    ratio = np.ones(len(uid), dtype="float64")
    for positions in uid.groupby(uid.to_numpy(), sort=False).indices.values():
        order = np.argsort(dt[positions], kind="stable")
        rows = positions[order]
        ts, amt = dt[rows], amount[rows]
        for k, row in enumerate(rows):
            count[row], mean = window_features(ts, amt, ts[k])
            ratio[row] = _ratio(amt[k], mean)
    return count, ratio


def _online_history_features(
    uid: pd.Series, dt: np.ndarray, amount: np.ndarray, history: History
) -> tuple[np.ndarray, np.ndarray]:
    count = np.zeros(len(uid), dtype="int64")
    ratio = np.ones(len(uid), dtype="float64")
    cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for row, key in enumerate(uid.to_numpy()):
        if key not in cache:
            events = sorted(history.get(key, ()))
            cache[key] = (
                np.array([e[0] for e in events], dtype="float64"),
                np.array([e[1] for e in events], dtype="float64"),
            )
        ts, amt = cache[key]
        count[row], mean = window_features(ts, amt, dt[row])
        ratio[row] = _ratio(amount[row], mean)
    return count, ratio


def compute_features(df: pd.DataFrame, history: History | None = None) -> pd.DataFrame:
    """Return ``card_uid`` plus ``MODEL_FEATURES`` for each row of ``df`` (same index and order).

    Args:
        df: raw transactions with the schema column names (``TransactionDT`` and every column
            of ``RAW_FEATURES``). The label and ids are not needed.
        history: ``None`` for batch/training: each row sees earlier rows of ``df``. For online
            scoring pass ``{card_uid: [(timestamp, amount), ...]}``; rows of ``df`` then do not
            see each other, only ``history``. Events at or after a row's time are ignored.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns for feature computation: {missing}")

    uid = make_card_uid(df)
    dt = df[schema.TIME_COLUMN].to_numpy(dtype="float64")
    amount = df["TransactionAmt"].to_numpy(dtype="float64")
    if history is None:
        count, ratio = _batch_history_features(uid, dt, amount)
    else:
        count, ratio = _online_history_features(uid, dt, amount, history)

    out = df[RAW_FEATURES].copy()
    out.insert(0, "card_uid", uid)
    out["txn_count_24h"] = count
    out["amt_ratio_to_card_mean"] = ratio
    out["hour_of_day"] = ((dt // SECONDS_PER_HOUR) % HOURS_PER_DAY).astype("int64")
    return out
