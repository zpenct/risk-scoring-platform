"""Population Stability Index (PSI) and the reference statistics it compares against.

PSI = sum over bins of ``(actual - expected) * ln(actual / expected)``.

A *reference* describes a training-time distribution as bin proportions:

* numeric series: quantile bin edges (at most ``n_bins`` bins) plus one extra bin for missing
  values. Values below the first edge and above the last edge fall into the outer bins, so a
  shift beyond the training range is visible.
* categorical series: one proportion per category plus an ``other`` bin (categories that were not
  in the reference) and a bin for missing values.

References are plain JSON-serializable dicts (saved to ``models/vN/reference_stats.json``).
Empty bins never produce ``nan`` or ``inf``: proportions are clipped at ``eps`` before the
logarithm. Proportions are not renormalized after clipping (the effect is below ``n_bins * eps``).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from riskplat.config import DriftConfig

DEFAULT_BINS = 10
DEFAULT_EPS = 1e-6
KIND_NUMERIC = "numeric"
KIND_CATEGORICAL = "categorical"
STATUS_OK = "ok"
STATUS_WARN = "warn"
STATUS_CRITICAL = "critical"

# Feature name used in ``drift_daily`` -> column of the feature table (``features_daily``).
MONITORED_FEATURES: dict[str, str] = {
    "transaction_amt": "TransactionAmt",
    "txn_count_24h": "txn_count_24h",
    "amt_ratio_to_card_mean": "amt_ratio_to_card_mean",
    "c1": "C1",
    "c13": "C13",
    "d1": "D1",
    "product_cd": "ProductCD",
}
SCORE_FEATURE = "score"

Reference = dict[str, Any]


def _is_numeric(series: pd.Series) -> bool:
    return pd.api.types.is_numeric_dtype(series) or pd.api.types.is_bool_dtype(series)


def _numeric_values(series: pd.Series) -> tuple[np.ndarray, int]:
    """Finite values as float64, and the number of missing (NaN, None or infinite) entries."""
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype="float64")
    finite = np.isfinite(values)
    return values[finite], int((~finite).sum())


def _numeric_bin_counts(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Counts per bin ``(-inf, e1], (e1, e2], ..., (ek, inf)`` (``len(edges) + 1`` bins)."""
    index = np.searchsorted(edges, values, side="left")
    return np.bincount(index, minlength=len(edges) + 1)


def make_reference(series: pd.Series, n_bins: int = DEFAULT_BINS) -> Reference:
    """Describe the distribution of ``series`` (numeric or categorical) as bin proportions.

    Raises ``ValueError`` for an empty series or ``n_bins < 2``.
    """
    if n_bins < 2:
        raise ValueError(f"n_bins must be at least 2, got {n_bins}")
    n = len(series)
    if n == 0:
        raise ValueError("Cannot build a reference from an empty series")

    if _is_numeric(series):
        values, n_missing = _numeric_values(series)
        if len(values) == 0:
            raise ValueError("Cannot build a numeric reference: every value is missing")
        quantiles = np.quantile(values, np.linspace(0, 1, n_bins + 1)[1:-1])
        edges = np.unique(quantiles)  # discrete features repeat quantiles; keep each edge once
        counts = _numeric_bin_counts(values, edges)
        return {
            "kind": KIND_NUMERIC,
            "n": n,
            "edges": [float(e) for e in edges],
            "proportions": [float(c) / n for c in counts],
            "missing": n_missing / n,
        }

    labels = series.astype("object")
    present = labels[labels.notna()]
    counts_by_category = present.astype(str).value_counts()
    return {
        "kind": KIND_CATEGORICAL,
        "n": n,
        "categories": {str(name): float(c) / n for name, c in counts_by_category.items()},
        "missing": float(n - len(present)) / n,
    }


def _actual_proportions(reference: Reference, actual: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Expected and actual proportions over the same bins (in the same order)."""
    n = len(actual)
    if n == 0:
        raise ValueError("Cannot compute PSI for an empty series")
    kind = reference.get("kind")

    if kind == KIND_NUMERIC:
        values, n_missing = _numeric_values(actual)
        edges = np.asarray(reference["edges"], dtype="float64")
        counts = _numeric_bin_counts(values, edges)
        expected = np.array([*reference["proportions"], reference["missing"]], dtype="float64")
        observed = np.array([*counts, n_missing], dtype="float64") / n
        return expected, observed

    if kind == KIND_CATEGORICAL:
        categories: dict[str, float] = reference["categories"]
        labels = actual.astype("object")
        present = labels[labels.notna()].astype(str)
        counts_by_category = present.value_counts()
        known = [float(counts_by_category.get(name, 0)) for name in categories]
        unseen = float(len(present) - sum(known))  # categories the reference never saw
        n_missing = float(n - len(present))
        expected = np.array([*categories.values(), 0.0, reference["missing"]], dtype="float64")
        observed = np.array([*known, unseen, n_missing], dtype="float64") / n
        return expected, observed

    raise ValueError(f"Unknown reference kind {kind!r}")


def psi_from_proportions(
    expected: np.ndarray, actual: np.ndarray, eps: float = DEFAULT_EPS
) -> float:
    """PSI of two proportion vectors over the same bins (each is clipped at ``eps``)."""
    e = np.clip(np.asarray(expected, dtype="float64"), eps, None)
    a = np.clip(np.asarray(actual, dtype="float64"), eps, None)
    return float(np.sum((a - e) * np.log(a / e)))


def compute_psi(reference: Reference, actual: pd.Series, eps: float = DEFAULT_EPS) -> float:
    """PSI of ``actual`` against a reference made by ``make_reference``.

    Always a finite, non-negative number. Raises ``ValueError`` for an empty ``actual``.
    """
    expected, observed = _actual_proportions(reference, actual)
    return psi_from_proportions(expected, observed, eps)


def status_for(psi: float, drift: DriftConfig) -> str:
    """``ok`` below ``warn_threshold``, ``critical`` above ``critical_threshold``, else ``warn``."""
    if math.isnan(psi):
        raise ValueError("PSI is NaN")
    if psi > drift.critical_threshold:
        return STATUS_CRITICAL
    if psi >= drift.warn_threshold:
        return STATUS_WARN
    return STATUS_OK


def monitored_series(
    features: pd.DataFrame, scores: pd.Series | np.ndarray
) -> dict[str, pd.Series]:
    """The series that are monitored, by drift feature name (the seven features and the score).

    ``features`` needs the columns in ``MONITORED_FEATURES``; ``scores`` has one value per row.
    """
    missing = [c for c in MONITORED_FEATURES.values() if c not in features.columns]
    if missing:
        raise ValueError(f"Feature table is missing monitored columns {missing}")
    if len(scores) != len(features):
        raise ValueError(f"{len(scores)} scores for {len(features)} feature rows")
    series = {
        name: features[column].reset_index(drop=True) for name, column in MONITORED_FEATURES.items()
    }
    series[SCORE_FEATURE] = pd.Series(np.asarray(scores, dtype="float64"))
    return series


def build_reference_stats(
    features: pd.DataFrame,
    scores: pd.Series | np.ndarray,
    n_bins: int = DEFAULT_BINS,
    **metadata: Any,
) -> dict[str, Any]:
    """Reference statistics of every monitored feature and of the score, for one model.

    Extra keyword arguments (for example ``version`` or ``source_split``) are stored next to
    the statistics so the file explains itself.
    """
    return {
        **metadata,
        "n_bins": n_bins,
        "n_rows": len(features),
        "features": {
            name: make_reference(series, n_bins)
            for name, series in monitored_series(features, scores).items()
        },
    }
