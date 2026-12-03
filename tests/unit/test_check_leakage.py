import dataclasses

import pandas as pd
import pytest

from riskplat.features import compute_features
from riskplat.release.checks import (
    check_label_shuffle,
    check_no_future_features,
    check_time_vs_random_split,
)


def _with_features(ctx, *extra: str):
    bundle = ctx.candidate_bundle
    meta = {**bundle.metadata, "features": [*bundle.metadata["features"], *extra]}
    ctx.candidate_bundle = dataclasses.replace(bundle, metadata=meta)
    return ctx


def _label_leaking_features(df: pd.DataFrame, history=None) -> pd.DataFrame:
    out = compute_features(df, history)
    out["leaky"] = df["isFraud"].to_numpy()  # a column derived from the label
    return out


def _future_leaking_features(df: pd.DataFrame, history=None) -> pd.DataFrame:
    out = compute_features(df, history)
    # Counts every row of the card in the data it is given, later rows included.
    out["future_count"] = out.groupby("card_uid")["card_uid"].transform("size")
    return out


def _with_release(ctx, **changes):
    ctx.cfg = ctx.cfg.model_copy(update={"release": ctx.cfg.release.model_copy(update=changes)})
    return ctx


# check_label_shuffle


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_label_shuffle_passes_for_a_clean_candidate(make_ctx, version: str) -> None:
    check = check_label_shuffle(make_ctx(candidate=version, champion=None))
    assert check.passed, check.details
    assert check.name == "label_shuffle"
    assert check.severity == "blocker"
    assert "base rate" in check.details


def test_label_shuffle_collapses_to_the_base_rate_while_the_real_model_does_not(make_ctx) -> None:
    ctx = make_ctx()
    check = check_label_shuffle(ctx)
    shuffled_ap = float(check.details.split("labels ")[1].split(" vs")[0])
    base_rate = float(check.details.split("base rate ")[1].split(" ")[0])
    real_ap = ctx.metrics("v2", "val")["pr_auc"]
    assert shuffled_ap < base_rate + 0.02
    assert real_ap > 3 * shuffled_ap


def test_label_shuffle_fails_when_the_margin_is_exceeded(make_ctx) -> None:
    # A negative margin makes any result count as "far above chance".
    check = check_label_shuffle(_with_release(make_ctx(), shuffle_margin=-1.0))
    assert not check.passed
    assert check.severity == "blocker"
    assert "suspect leakage" in check.details


# check_time_vs_random_split


def test_time_vs_random_reports_both_numbers_and_never_blocks(make_ctx) -> None:
    check = check_time_vs_random_split(make_ctx())
    assert check.severity == "warning"
    assert "time split" in check.details and "random split" in check.details
    assert check.passed or "overstate" in check.details


def test_time_vs_random_passes_with_a_generous_margin(make_ctx) -> None:
    check = check_time_vs_random_split(_with_release(make_ctx(), random_split_margin=1.0))
    assert check.passed


def test_time_vs_random_warns_when_the_margin_is_exceeded(make_ctx) -> None:
    check = check_time_vs_random_split(_with_release(make_ctx(), random_split_margin=-1.0))
    assert not check.passed
    assert check.severity == "warning"
    assert "overstate" in check.details


# check_no_future_features


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_no_future_features_passes_for_the_real_feature_module(make_ctx, version: str) -> None:
    check = check_no_future_features(make_ctx(candidate=version, champion=None))
    assert check.passed, check.details
    assert "identical on data cut at 3 points" in check.details


def test_no_future_features_catches_a_feature_derived_from_the_label(make_ctx) -> None:
    ctx = _with_features(make_ctx(feature_fn=_label_leaking_features), "leaky")
    check = check_no_future_features(ctx)
    assert not check.passed
    assert check.severity == "blocker"
    assert "label leak" in check.details
    assert "leaky" in check.details


def test_no_future_features_catches_a_feature_that_uses_later_rows(make_ctx) -> None:
    ctx = _with_features(make_ctx(feature_fn=_future_leaking_features), "future_count")
    check = check_no_future_features(ctx)
    assert not check.passed
    assert "they use the future" in check.details
    assert "future_count" in check.details
    assert "label leak" not in check.details


def test_no_future_features_threshold_comes_from_config(make_ctx) -> None:
    # With a very low limit the strongest honest feature already counts as a leak.
    ctx = _with_release(make_ctx(), leak_auc_threshold=0.51)
    check = check_no_future_features(ctx)
    assert not check.passed
    assert "label leak" in check.details
