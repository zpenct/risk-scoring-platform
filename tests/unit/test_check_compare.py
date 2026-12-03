import dataclasses

import numpy as np
import pandas as pd
import pytest

from riskplat.features import compute_features
from riskplat.release.checks import (
    check_cost_improvement,
    check_data_source_consistent,
    check_distribution_match,
    check_not_worse_than_champion,
    check_threshold_valid,
    psi_value,
)


def _with_metadata(ctx, **changes):
    bundle = ctx.candidate_bundle
    ctx.candidate_bundle = dataclasses.replace(bundle, metadata={**bundle.metadata, **changes})
    return ctx


def _scaled_serving_amounts(factor: float):
    """Feature function whose online path multiplies the amount (a train/serve skew)."""

    def feature_fn(df: pd.DataFrame, history=None) -> pd.DataFrame:
        out = compute_features(df, history)
        if history is not None:
            out["TransactionAmt"] = out["TransactionAmt"] * factor
        return out

    return feature_fn


# check_not_worse_than_champion


def test_not_worse_passes_when_candidate_beats_champion(make_ctx) -> None:
    check = check_not_worse_than_champion(make_ctx(candidate="v2", champion="v1"))
    assert check.passed, check.details
    assert not check.skipped
    assert "val" in check.details and "test" in check.details


def test_not_worse_fails_when_candidate_is_worse(make_ctx) -> None:
    check = check_not_worse_than_champion(make_ctx(candidate="v1", champion="v2"))
    assert not check.passed
    assert check.severity == "blocker"
    assert "worse on" in check.details


def test_not_worse_honours_the_tolerance(make_ctx) -> None:
    ctx = make_ctx(candidate="v1", champion="v2")
    loose = ctx.cfg.release.model_copy(update={"pr_auc_tolerance": 1.0})
    ctx.cfg = ctx.cfg.model_copy(update={"release": loose})
    assert check_not_worse_than_champion(ctx).passed


@pytest.mark.parametrize("check", [check_not_worse_than_champion, check_cost_improvement])
def test_comparison_checks_skip_without_a_champion(make_ctx, check) -> None:
    result = check(make_ctx(candidate="v2", champion=None))
    assert result.passed
    assert result.skipped
    assert "no champion" in result.details


@pytest.mark.parametrize("check", [check_not_worse_than_champion, check_cost_improvement])
def test_comparison_checks_skip_when_candidate_is_the_champion(make_ctx, check) -> None:
    result = check(make_ctx(candidate="v2", champion="v2"))
    assert result.passed
    assert result.skipped
    assert "is the champion" in result.details


# check_cost_improvement


def test_cost_improvement_passes_when_candidate_is_cheaper(make_ctx) -> None:
    check = check_cost_improvement(make_ctx(candidate="v2", champion="v1"))
    assert check.passed, check.details
    assert "test expected cost v2" in check.details


def test_cost_improvement_fails_when_candidate_is_more_expensive(make_ctx) -> None:
    check = check_cost_improvement(make_ctx(candidate="v1", champion="v2"))
    assert not check.passed
    assert check.severity == "blocker"


def test_cost_improvement_fails_without_a_stored_threshold(make_ctx) -> None:
    ctx = _with_metadata(make_ctx(candidate="v2", champion="v1"), threshold=None)
    check = check_cost_improvement(ctx)
    assert not check.passed
    assert "no stored threshold" in check.details


# check_threshold_valid


def test_threshold_valid_passes_for_a_trained_model(make_ctx) -> None:
    check = check_threshold_valid(make_ctx())
    assert check.passed, check.details
    assert "chosen on val" in check.details


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        ({"threshold": None}, "no threshold"),
        ({"threshold": 1.5}, "outside (0, 1)"),
        ({"threshold": 0.0}, "outside (0, 1)"),
        ({"threshold_selected_on": "test"}, "expected 'val'"),
        ({"threshold_selected_on": None}, "expected 'val'"),
        ({"threshold": 0.0001}, "alert rate"),  # flags nearly every row
        ({"threshold": 0.9999}, "alert rate"),  # flags nearly none
    ],
)
def test_threshold_valid_fails(make_ctx, changes: dict, expected: str) -> None:
    check = check_threshold_valid(_with_metadata(make_ctx(), **changes))
    assert not check.passed
    assert check.severity == "blocker"
    assert expected in check.details


# check_data_source_consistent


def test_data_source_consistent_passes_and_fails(make_ctx) -> None:
    assert check_data_source_consistent(make_ctx()).passed
    bad = check_data_source_consistent(_with_metadata(make_ctx(), data_source="real"))
    assert not bad.passed
    assert "v2 trained on real" in bad.details


# check_distribution_match and psi_value


def test_psi_of_a_sample_against_itself_is_zero_and_shift_is_large() -> None:
    rng = np.random.default_rng(0)
    base = pd.Series(rng.normal(size=5000))
    assert psi_value(base, base) == pytest.approx(0.0, abs=1e-9)
    assert psi_value(base, pd.Series(rng.normal(size=5000))) < 0.05
    assert psi_value(base, base + 2.0) > 0.25


def test_psi_handles_categories_missing_values_and_constants() -> None:
    reference = pd.Series(["W"] * 90 + ["C"] * 10)
    assert psi_value(reference, reference) == pytest.approx(0.0, abs=1e-9)
    unseen = pd.Series(["S"] * 100)  # a category the reference never had
    assert np.isfinite(psi_value(reference, unseen))
    assert psi_value(reference, unseen) > 0.25
    constant = pd.Series([1.0] * 50)
    assert psi_value(constant, constant) == pytest.approx(0.0, abs=1e-9)
    assert np.isfinite(psi_value(pd.Series([1.0, 2.0, np.nan]), pd.Series([np.nan, 1.0, 5.0])))
    with pytest.raises(ValueError, match="at least one"):
        psi_value(pd.Series([np.nan]), pd.Series([1.0]))


def test_distribution_match_passes_when_serving_matches_training(make_ctx) -> None:
    check = check_distribution_match(make_ctx())
    assert check.passed, check.details
    assert "TransactionAmt=" in check.details
    assert "ProductCD=" in check.details


def test_distribution_match_warns_for_a_moderate_shift(make_ctx) -> None:
    check = check_distribution_match(make_ctx(feature_fn=_scaled_serving_amounts(1.4)))
    assert not check.passed
    assert check.severity == "warning"
    assert "TransactionAmt is above the warn level" in check.details


def test_distribution_match_blocks_for_a_large_shift(make_ctx) -> None:
    check = check_distribution_match(make_ctx(feature_fn=_scaled_serving_amounts(2.0)))
    assert not check.passed
    assert check.severity == "blocker"
    assert "TransactionAmt is above the block level" in check.details
