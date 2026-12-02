import inspect
import json

import numpy as np
import pytest

from riskplat.config import Config, SplitsConfig, load_config
from riskplat.data.synthetic import generate
from riskplat.models.evaluate import expected_cost
from riskplat.models.threshold import cost_curve, select_threshold
from riskplat.models.train import train_all

Y = [0, 0, 1, 1]
S = [0.1, 0.4, 0.35, 0.8]


# select_threshold


def test_hand_computed_thresholds() -> None:
    # Costs at thresholds 0.1, 0.35, 0.4, 0.8, above max: ratio 10 -> 2, 1, 11, 10, 20.
    assert select_threshold(Y, S, cost_fn=10, cost_fp=1) == 0.35
    thresholds, costs = cost_curve(Y, S, cost_fn=10, cost_fp=1)
    assert thresholds[:4].tolist() == [0.1, 0.35, 0.4, 0.8]
    assert costs.tolist() == [2.0, 1.0, 11.0, 10.0, 20.0]


def test_tie_goes_to_the_higher_threshold() -> None:
    # Ratio 1: 0.35 and 0.8 both cost 1; the higher one flags fewer rows.
    assert select_threshold(Y, S, cost_fn=1, cost_fp=1) == 0.8


def test_curve_matches_expected_cost_function() -> None:
    rng = np.random.default_rng(0)
    scores = rng.random(500)
    labels = (rng.random(500) < scores**2).astype(int)
    thresholds, costs = cost_curve(labels, scores, cost_fn=7, cost_fp=2)
    for index in rng.choice(len(thresholds), size=25, replace=False):
        assert costs[index] == expected_cost(labels, scores, thresholds[index], 7, 2)


def test_nothing_flagged_when_no_fraud() -> None:
    scores = np.array([0.2, 0.5, 0.9])
    threshold = select_threshold([0, 0, 0], scores, cost_fn=10, cost_fp=1)
    assert threshold > scores.max()


@pytest.mark.parametrize("ratio", [1, 10, 50])
def test_threshold_matches_theory_on_calibrated_scores(ratio: int) -> None:
    # For calibrated probabilities the cost-minimizing threshold is cost_fp / (cost_fp + cost_fn).
    rng = np.random.default_rng(7)
    scores = rng.beta(0.6, 2.5, 200_000)
    labels = (rng.random(len(scores)) < scores).astype(int)
    found = select_threshold(labels, scores, cost_fn=ratio, cost_fp=1)
    assert found == pytest.approx(1 / (1 + ratio), abs=0.02 if ratio < 50 else 0.01)


def test_threshold_changes_with_cost_ratio() -> None:
    rng = np.random.default_rng(7)
    scores = rng.beta(0.6, 2.5, 50_000)
    labels = (rng.random(len(scores)) < scores).astype(int)
    found = [select_threshold(labels, scores, cost_fn=r, cost_fp=1) for r in (1, 10, 50)]
    assert found[0] > found[1] > found[2]


def test_candidates_are_limited_for_large_inputs() -> None:
    scores = np.random.default_rng(1).random(50_000)
    labels = (scores > 0.97).astype(int)
    thresholds, _ = cost_curve(labels, scores, 10, 1, max_candidates=200)
    assert len(thresholds) <= 201


def test_invalid_costs_rejected() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        select_threshold(Y, S, cost_fn=-1, cost_fp=1)


def test_select_threshold_accepts_validation_data_only() -> None:
    parameters = list(inspect.signature(select_threshold).parameters)
    assert parameters == ["y_val", "s_val", "cost_fn", "cost_fp"]


# Integration with training


@pytest.fixture(scope="module")
def small_cfg(tmp_path_factory: pytest.TempPathFactory) -> Config:
    splits = SplitsConfig(
        train_start=0, train_end=9, val_start=10, val_end=14, test_start=15, test_end=19
    )
    root = tmp_path_factory.mktemp("threshold")
    return load_config(env={}).model_copy(update={"root": root, "splits": splits})


@pytest.fixture(scope="module")
def small_raw():
    return generate(n_days=20, rows_per_day=200, seed=4)


@pytest.fixture(scope="module")
def trained(small_cfg: Config, small_raw) -> dict:
    return train_all(small_cfg, raw=small_raw, models_dir=small_cfg.models_dir / "base")


def test_metadata_has_threshold_cost_ratio_and_all_split_metrics(
    small_cfg: Config, trained
) -> None:
    for version in ("v1", "v2"):
        path = small_cfg.models_dir / "base" / version / "metadata.json"
        meta = json.loads(path.read_text(encoding="utf-8"))
        assert meta["threshold"] == trained[version]["threshold"]
        assert 0.0 < meta["threshold"] <= 1.0
        assert meta["cost_ratio"] == 10
        for split in ("train", "val", "test"):
            metrics = meta["metrics"][split]
            assert {"pr_auc", "recall_at_precision_90", "expected_cost", "n", "fraud_rate"} <= set(
                metrics
            )
            assert metrics["threshold"] == meta["threshold"]


def test_plot_is_saved(small_cfg: Config, trained) -> None:
    for version in ("v1", "v2"):
        path = small_cfg.reports_dir / "figures" / f"threshold_{version}.png"
        assert path.is_file()
        assert path.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_test_labels_do_not_influence_threshold_or_model(
    small_cfg: Config, small_raw, trained
) -> None:
    flipped = small_raw.copy()
    is_test = flipped["TransactionDT"] // 86_400 >= 15
    flipped.loc[is_test, "isFraud"] = 1 - flipped.loc[is_test, "isFraud"]
    other = train_all(small_cfg, raw=flipped, models_dir=small_cfg.models_dir / "flipped")
    for version in ("v1", "v2"):
        assert other[version]["threshold"] == trained[version]["threshold"]
        assert other[version]["metrics"]["train"] == trained[version]["metrics"]["train"]
        assert other[version]["metrics"]["val"] == trained[version]["metrics"]["val"]
        assert other[version]["metrics"]["test"] != trained[version]["metrics"]["test"]


def test_cost_ratio_from_config_changes_trained_threshold(small_cfg: Config, small_raw) -> None:
    found = {}
    for ratio in (1.0, 10.0, 50.0):
        cfg = small_cfg.model_copy(update={"cost_ratio": ratio})
        result = train_all(cfg, raw=small_raw, models_dir=cfg.models_dir / f"ratio{ratio:g}")
        assert result["v2"]["cost_ratio"] == ratio
        found[ratio] = result["v2"]["threshold"]
    assert found[1.0] >= found[10.0] >= found[50.0]
    assert found[1.0] != found[50.0]
