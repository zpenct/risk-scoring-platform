"""Cost-based decision threshold.

The threshold minimizes ``FN * cost_fn + FP * cost_fp`` on the validation split (decision D15).
Test data is never an input of this module: ``select_threshold`` only accepts validation
labels and scores.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from riskplat.models.evaluate import as_arrays

MAX_CANDIDATES = 1000


def _candidates(scores: np.ndarray, max_candidates: int) -> np.ndarray:
    """Ascending candidate thresholds: unique scores (or their quantiles) plus "flag nothing"."""
    unique = np.unique(scores)
    if len(unique) > max_candidates:
        quantiles = np.quantile(scores, np.linspace(0.0, 1.0, max_candidates), method="lower")
        unique = np.unique(quantiles)
    return np.append(unique, np.nextafter(scores.max(), np.inf))


def cost_curve(
    y: Any,
    s: Any,
    cost_fn: float,
    cost_fp: float,
    max_candidates: int = MAX_CANDIDATES,
) -> tuple[np.ndarray, np.ndarray]:
    """Candidate thresholds (ascending) and the total expected cost at each.

    A row is flagged when ``score >= threshold``. The last candidate is just above the highest
    score, which flags nothing.
    """
    if cost_fn < 0 or cost_fp < 0:
        raise ValueError("costs must be non-negative")
    if max_candidates < 2:
        raise ValueError("max_candidates must be at least 2")
    y_arr, s_arr = as_arrays(y, s)
    thresholds = _candidates(s_arr, max_candidates)

    order = np.argsort(s_arr, kind="stable")
    sorted_scores = s_arr[order]
    positives_below = np.concatenate([[0], np.cumsum(y_arr[order])])
    total_positives = int(y_arr.sum())
    n = len(y_arr)

    below = np.searchsorted(sorted_scores, thresholds, side="left")
    false_negatives = positives_below[below]
    flagged = n - below
    false_positives = flagged - (total_positives - false_negatives)
    costs = false_negatives * cost_fn + false_positives * cost_fp
    return thresholds, costs.astype("float64")


def select_threshold(y_val: Any, s_val: Any, cost_fn: float, cost_fp: float) -> float:
    """Threshold with the lowest expected cost on validation data.

    Ties go to the higher threshold (fewer rows flagged).
    """
    thresholds, costs = cost_curve(y_val, s_val, cost_fn, cost_fp)
    best = np.flatnonzero(costs == costs.min())[-1]
    return float(thresholds[best])


def plot_cost_curve(
    thresholds: np.ndarray,
    costs: np.ndarray,
    chosen: float,
    path: Path,
    title: str,
) -> Path:
    """Save a cost-versus-threshold plot (PNG) and return its path."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path.parent.mkdir(parents=True, exist_ok=True)
    figure, axis = plt.subplots(figsize=(6.5, 4))
    axis.plot(thresholds, costs, color="#1f77b4")
    axis.axvline(chosen, color="#d62728", linestyle="--", label=f"chosen threshold {chosen:.4f}")
    axis.set_xlabel("threshold (flag when score >= threshold)")
    axis.set_ylabel("expected cost on validation")
    axis.set_title(title)
    axis.legend()
    figure.tight_layout()
    figure.savefig(path, dpi=120)
    plt.close(figure)
    return path
