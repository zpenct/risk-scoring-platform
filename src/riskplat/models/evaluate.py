"""Metrics for imbalanced fraud data: PR-AUC, recall at a precision target, expected cost.

Accuracy is deliberately not reported (decision D7). Decisions use ``score >= threshold``.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from riskplat.data import schema

PRECISION_TARGET = 0.9


class Scorer(Protocol):
    """Anything with ``score(features) -> probabilities`` (for example ``ModelBundle``)."""

    def score(self, features: pd.DataFrame) -> np.ndarray: ...


def _as_arrays(y: Any, s: Any) -> tuple[np.ndarray, np.ndarray]:
    y_arr = np.asarray(y)
    s_arr = np.asarray(s, dtype="float64")
    if y_arr.ndim != 1 or s_arr.ndim != 1 or len(y_arr) != len(s_arr):
        raise ValueError("y and scores must be one-dimensional arrays of the same length")
    if len(y_arr) == 0:
        raise ValueError("y and scores must not be empty")
    if not np.isin(y_arr, (0, 1)).all():
        raise ValueError("y must contain only 0 and 1")
    if not np.isfinite(s_arr).all():
        raise ValueError("scores must be finite")
    return y_arr.astype("int64"), s_arr


def _require_positives(y: np.ndarray) -> None:
    if y.sum() == 0:
        raise ValueError("y has no positive labels; the metric is undefined")


def pr_auc(y: Any, s: Any) -> float:
    """Area under the precision-recall curve (average precision)."""
    y_arr, s_arr = _as_arrays(y, s)
    _require_positives(y_arr)
    return float(average_precision_score(y_arr, s_arr))


def recall_at_precision(y: Any, s: Any, p: float = PRECISION_TARGET) -> float:
    """Highest recall reachable with precision >= ``p``. Returns 0.0 if ``p`` is unreachable."""
    if not 0.0 < p <= 1.0:
        raise ValueError("p must be in (0, 1]")
    y_arr, s_arr = _as_arrays(y, s)
    _require_positives(y_arr)
    precision, recall, _ = precision_recall_curve(y_arr, s_arr)
    # The last point (precision 1, recall 0) has no threshold; recall 0 never raises the maximum.
    reachable = recall[precision >= p]
    return float(reachable.max()) if len(reachable) else 0.0


def _confusion_errors(y: np.ndarray, s: np.ndarray, threshold: float) -> tuple[int, int]:
    flagged = s >= threshold
    false_negatives = int(((y == 1) & ~flagged).sum())
    false_positives = int(((y == 0) & flagged).sum())
    return false_negatives, false_positives


def expected_cost(y: Any, s: Any, threshold: float, cost_fn: float, cost_fp: float) -> float:
    """Total cost ``FN * cost_fn + FP * cost_fp`` when flagging ``score >= threshold``."""
    if cost_fn < 0 or cost_fp < 0:
        raise ValueError("costs must be non-negative")
    y_arr, s_arr = _as_arrays(y, s)
    false_negatives, false_positives = _confusion_errors(y_arr, s_arr, threshold)
    return float(false_negatives * cost_fn + false_positives * cost_fp)


def evaluate_scores(
    y: Any,
    s: Any,
    threshold: float | None = None,
    *,
    cost_fn: float | None = None,
    cost_fp: float | None = None,
) -> dict[str, float | int]:
    """Metrics for labels ``y`` and scores ``s``.

    Always returns ``n``, ``fraud_rate``, ``pr_auc`` and ``recall_at_precision_90``. With a
    ``threshold`` (then ``cost_fn`` and ``cost_fp`` are required) it also returns
    ``threshold``, ``expected_cost``, ``false_negatives`` and ``false_positives``.
    """
    y_arr, s_arr = _as_arrays(y, s)
    key = f"recall_at_precision_{round(PRECISION_TARGET * 100)}"
    metrics: dict[str, float | int] = {
        "n": int(len(y_arr)),
        "fraud_rate": float(y_arr.mean()),
        "pr_auc": pr_auc(y_arr, s_arr),
        key: recall_at_precision(y_arr, s_arr, PRECISION_TARGET),
    }
    if threshold is not None:
        if cost_fn is None or cost_fp is None:
            raise ValueError("cost_fn and cost_fp are required when a threshold is given")
        false_negatives, false_positives = _confusion_errors(y_arr, s_arr, threshold)
        metrics.update(
            threshold=float(threshold),
            expected_cost=float(false_negatives * cost_fn + false_positives * cost_fp),
            false_negatives=false_negatives,
            false_positives=false_positives,
        )
    return metrics


def evaluate_split(
    model: Scorer,
    df: pd.DataFrame,
    threshold: float | None = None,
    *,
    cost_fn: float | None = None,
    cost_fp: float | None = None,
    label_column: str = schema.LABEL_COLUMN,
) -> dict[str, float | int]:
    """Score ``df`` (feature columns plus the label column) with ``model`` and evaluate it."""
    if label_column not in df.columns:
        raise ValueError(f"df has no label column {label_column!r}")
    scores = model.score(df)
    return evaluate_scores(df[label_column], scores, threshold, cost_fn=cost_fn, cost_fp=cost_fp)
