import numpy as np
import pandas as pd
import pytest

from riskplat.models.evaluate import (
    evaluate_scores,
    evaluate_split,
    expected_cost,
    pr_auc,
    recall_at_precision,
)

# Ranked by score: 0.8 (fraud), 0.4 (ok), 0.35 (fraud), 0.1 (ok).
Y = [0, 0, 1, 1]
S = [0.1, 0.4, 0.35, 0.8]


def test_pr_auc_hand_computed() -> None:
    # Recall 0.5 at precision 1, recall 1.0 at precision 2/3: 0.5 * 1 + 0.5 * 2/3.
    assert pr_auc(Y, S) == pytest.approx(5 / 6)


def test_pr_auc_perfect_and_worst_ranking() -> None:
    assert pr_auc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]) == pytest.approx(1.0)
    # Fraud ranked last: precision at full recall is 2/4.
    assert pr_auc([1, 1, 0, 0], [0.1, 0.2, 0.8, 0.9]) < 0.6


@pytest.mark.parametrize(("p", "expected"), [(0.5, 1.0), (0.6, 1.0), (0.9, 0.5), (1.0, 0.5)])
def test_recall_at_precision_hand_computed(p: float, expected: float) -> None:
    assert recall_at_precision(Y, S, p) == pytest.approx(expected)


def test_recall_at_precision_unreachable_returns_zero() -> None:
    # Best precision anywhere on the curve is 0.5, so a 0.9 target cannot be reached.
    assert recall_at_precision([1, 0, 1, 0], [0.1, 0.2, 0.3, 0.4], 0.9) == 0.0


def test_recall_at_precision_default_target_is_90_percent() -> None:
    assert recall_at_precision(Y, S) == recall_at_precision(Y, S, 0.9)


@pytest.mark.parametrize(
    ("threshold", "expected"),
    [
        (0.9, 20.0),  # nothing flagged: both frauds missed
        (0.8, 10.0),  # score == threshold is flagged; fraud 0.35 missed
        (0.4, 11.0),  # flags 0.4 (false positive) and 0.8; misses 0.35
        (0.35, 1.0),  # flags 0.4, 0.35, 0.8: one false positive
        (0.0, 2.0),  # everything flagged: two false positives
    ],
)
def test_expected_cost_hand_computed(threshold: float, expected: float) -> None:
    assert expected_cost(Y, S, threshold, cost_fn=10, cost_fp=1) == expected


def test_expected_cost_uses_both_costs() -> None:
    assert expected_cost(Y, S, 0.4, cost_fn=3, cost_fp=5) == 8.0


def test_evaluate_scores_without_threshold() -> None:
    metrics = evaluate_scores(Y, S)
    assert metrics == {
        "n": 4,
        "fraud_rate": 0.5,
        "pr_auc": pytest.approx(5 / 6),
        "recall_at_precision_90": 0.5,
    }


def test_evaluate_scores_with_threshold() -> None:
    metrics = evaluate_scores(Y, S, 0.4, cost_fn=10, cost_fp=1)
    assert metrics["threshold"] == 0.4
    assert metrics["expected_cost"] == 11.0
    assert (metrics["false_negatives"], metrics["false_positives"]) == (1, 1)
    with pytest.raises(ValueError, match="cost_fn and cost_fp"):
        evaluate_scores(Y, S, 0.4)


class _FixedScores:
    def __init__(self, scores: list[float]) -> None:
        self._scores = np.array(scores)

    def score(self, features: pd.DataFrame) -> np.ndarray:
        assert len(features) == len(self._scores)
        return self._scores


def test_evaluate_split_uses_model_scores_and_label_column() -> None:
    df = pd.DataFrame({"isFraud": Y, "x": [1, 2, 3, 4]})
    metrics = evaluate_split(_FixedScores(S), df, 0.35, cost_fn=10, cost_fp=1)
    assert metrics["expected_cost"] == 1.0
    assert metrics["pr_auc"] == pytest.approx(5 / 6)
    with pytest.raises(ValueError, match="label column"):
        evaluate_split(_FixedScores(S), df.drop(columns=["isFraud"]))


def test_invalid_inputs_are_rejected() -> None:
    with pytest.raises(ValueError, match="no positive labels"):
        pr_auc([0, 0, 0], [0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="same length"):
        pr_auc([0, 1], [0.1])
    with pytest.raises(ValueError, match="only 0 and 1"):
        pr_auc([0, 2], [0.1, 0.2])
    with pytest.raises(ValueError, match="finite"):
        pr_auc([0, 1], [0.1, float("nan")])
    with pytest.raises(ValueError, match="empty"):
        pr_auc([], [])
    with pytest.raises(ValueError, match="p must be"):
        recall_at_precision(Y, S, 0.0)
    with pytest.raises(ValueError, match="non-negative"):
        expected_cost(Y, S, 0.5, -1, 1)
