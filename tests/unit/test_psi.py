import json
import math

import numpy as np
import pandas as pd
import pytest

from riskplat.config import load_config
from riskplat.drift import psi
from riskplat.models.registry import read_reference_stats

DRIFT = load_config(env={}).drift


def _normal(n: int = 5000, mean: float = 0.0, seed: int = 1) -> pd.Series:
    return pd.Series(np.random.default_rng(seed).normal(mean, 1.0, n))


def test_psi_of_known_proportions_matches_hand_calculation() -> None:
    expected = np.array([0.5, 0.5])
    actual = np.array([0.8, 0.2])
    hand = 0.3 * math.log(0.8 / 0.5) + (-0.3) * math.log(0.2 / 0.5)
    assert hand == pytest.approx(0.41589, abs=1e-4)
    assert psi.psi_from_proportions(expected, actual) == pytest.approx(hand)


def test_psi_of_a_sample_against_itself_is_zero() -> None:
    sample = _normal()
    reference = psi.make_reference(sample)
    assert psi.compute_psi(reference, sample) == pytest.approx(0.0, abs=1e-9)


def test_psi_of_a_fresh_sample_from_the_same_distribution_is_small() -> None:
    reference = psi.make_reference(_normal(seed=1))
    assert psi.compute_psi(reference, _normal(seed=2)) < DRIFT.warn_threshold


def test_psi_of_a_clearly_shifted_sample_is_critical() -> None:
    reference = psi.make_reference(_normal())
    value = psi.compute_psi(reference, _normal(mean=2.0, seed=3))
    assert value > DRIFT.critical_threshold
    assert psi.status_for(value, DRIFT) == "critical"


def test_numeric_reference_uses_ten_quantile_bins_with_equal_mass() -> None:
    reference = psi.make_reference(_normal(10_000))
    assert reference["kind"] == "numeric"
    assert len(reference["edges"]) == 9
    assert reference["proportions"] == pytest.approx([0.1] * 10, abs=0.001)
    assert sum(reference["proportions"]) + reference["missing"] == pytest.approx(1.0)


def test_values_outside_the_training_range_land_in_the_outer_bins() -> None:
    reference = psi.make_reference(pd.Series(np.arange(100, dtype=float)))
    far = pd.Series([1e9] * 50 + [-1e9] * 50)
    value = psi.compute_psi(reference, far)
    assert math.isfinite(value)
    assert value > DRIFT.critical_threshold


def test_discrete_feature_with_repeated_quantiles_has_unique_edges() -> None:
    series = pd.Series([1] * 90 + [2] * 6 + [3] * 4)
    reference = psi.make_reference(series)
    assert reference["edges"] == sorted(set(reference["edges"]))
    assert psi.compute_psi(reference, series) == pytest.approx(0.0, abs=1e-9)


def test_constant_reference_and_empty_bins_stay_finite() -> None:
    reference = psi.make_reference(pd.Series([5.0] * 100))
    for actual in (pd.Series([5.0] * 10), pd.Series([6.0] * 10), pd.Series([4.0] * 10)):
        value = psi.compute_psi(reference, actual)
        assert math.isfinite(value)
        assert value >= 0


def test_missing_values_are_their_own_bin() -> None:
    reference = psi.make_reference(pd.Series([1.0, 2.0, 3.0, 4.0] * 25 + [np.nan] * 0))
    all_missing = pd.Series([np.nan] * 50)
    value = psi.compute_psi(reference, all_missing)
    assert math.isfinite(value)
    assert value > DRIFT.critical_threshold
    with_missing = psi.make_reference(pd.Series([1.0, 2.0] * 40 + [np.nan] * 20))
    assert with_missing["missing"] == pytest.approx(0.2)
    assert psi.compute_psi(with_missing, pd.Series([1.0, 2.0] * 40 + [np.nan] * 20)) == (
        pytest.approx(0.0, abs=1e-9)
    )


def test_infinite_values_count_as_missing_not_nan_psi() -> None:
    reference = psi.make_reference(_normal())
    value = psi.compute_psi(reference, pd.Series([np.inf, -np.inf, 0.0, 1.0]))
    assert math.isfinite(value)


def test_categorical_psi_against_itself_and_shifted() -> None:
    reference = psi.make_reference(pd.Series(["W"] * 70 + ["C"] * 20 + ["R"] * 10))
    assert reference["kind"] == "categorical"
    assert reference["categories"] == {"W": 0.7, "C": 0.2, "R": 0.1}
    same = pd.Series(["W"] * 70 + ["C"] * 20 + ["R"] * 10)
    assert psi.compute_psi(reference, same) == pytest.approx(0.0, abs=1e-9)
    shifted = pd.Series(["W"] * 20 + ["C"] * 20 + ["R"] * 60)
    assert psi.compute_psi(reference, shifted) > DRIFT.critical_threshold


def test_unseen_category_is_finite_and_counts_as_drift() -> None:
    reference = psi.make_reference(pd.Series(["W"] * 60 + ["C"] * 40))
    actual = pd.Series(["W"] * 30 + ["C"] * 20 + ["NEW"] * 50)
    value = psi.compute_psi(reference, actual)
    assert math.isfinite(value)
    assert value > DRIFT.critical_threshold


def test_category_missing_from_actual_is_finite() -> None:
    reference = psi.make_reference(pd.Series(["W"] * 50 + ["C"] * 50))
    value = psi.compute_psi(reference, pd.Series(["W"] * 100))
    assert math.isfinite(value)
    assert value > DRIFT.critical_threshold


def test_status_boundaries() -> None:
    assert psi.status_for(0.0, DRIFT) == "ok"
    assert psi.status_for(0.0999, DRIFT) == "ok"
    assert psi.status_for(0.1, DRIFT) == "warn"
    assert psi.status_for(0.25, DRIFT) == "warn"
    assert psi.status_for(0.2501, DRIFT) == "critical"


def test_invalid_input_is_rejected() -> None:
    with pytest.raises(ValueError, match="empty"):
        psi.make_reference(pd.Series([], dtype="float64"))
    with pytest.raises(ValueError, match="n_bins"):
        psi.make_reference(_normal(), n_bins=1)
    with pytest.raises(ValueError, match="every value is missing"):
        psi.make_reference(pd.Series([np.nan, np.nan]))
    reference = psi.make_reference(_normal())
    with pytest.raises(ValueError, match="empty"):
        psi.compute_psi(reference, pd.Series([], dtype="float64"))
    with pytest.raises(ValueError, match="NaN"):
        psi.status_for(float("nan"), DRIFT)


def test_reference_is_json_serializable_and_round_trips() -> None:
    frame = pd.DataFrame(
        {column: [1.0, 2.0, 3.0, 4.0] for column in psi.MONITORED_FEATURES.values()}
    )
    frame["ProductCD"] = ["W", "W", "C", "R"]
    stats = psi.build_reference_stats(frame, np.array([0.1, 0.2, 0.3, 0.4]), version="v9")
    loaded = json.loads(json.dumps(stats))
    assert loaded == stats
    assert set(loaded["features"]) == {*psi.MONITORED_FEATURES, psi.SCORE_FEATURE}
    assert loaded["version"] == "v9"
    assert loaded["features"]["product_cd"]["kind"] == "categorical"


def test_monitored_series_validates_columns_and_lengths() -> None:
    with pytest.raises(ValueError, match="missing monitored columns"):
        psi.monitored_series(pd.DataFrame({"TransactionAmt": [1.0]}), np.array([0.1]))
    frame = pd.DataFrame({column: [1.0, 2.0] for column in psi.MONITORED_FEATURES.values()})
    with pytest.raises(ValueError, match="scores"):
        psi.monitored_series(frame, np.array([0.1]))


def test_training_writes_reference_stats_for_both_versions(small_world) -> None:
    for version in ("v1", "v2"):
        stats = read_reference_stats(version, small_world.models_dir)
        assert stats["source_split"] == "train"
        assert stats["version"] == version
        assert set(stats["features"]) == {*psi.MONITORED_FEATURES, psi.SCORE_FEATURE}
        train_rows = int(small_world.raw["TransactionDT"].floordiv(86_400).le(9).sum())
        assert stats["n_rows"] == train_rows
