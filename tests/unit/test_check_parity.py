import dataclasses

import pandas as pd
import pytest

from riskplat.features import compute_features
from riskplat.release.checks import check_feature_parity, check_feature_schema


def _skewed_online_path(df: pd.DataFrame, history=None) -> pd.DataFrame:
    """Batch path is correct; the online path has an off-by-one in the 24h count."""
    out = compute_features(df, history)
    if history is not None:
        out["txn_count_24h"] = out["txn_count_24h"] + 1
    return out


# check_feature_schema


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_schema_passes_for_the_trained_models(make_ctx, version: str) -> None:
    check = check_feature_schema(make_ctx(candidate=version, champion=None))
    assert check.passed, check.details
    assert check.name == "feature_schema"
    assert check.severity == "blocker"


def test_schema_fails_for_a_feature_the_module_does_not_produce(make_ctx) -> None:
    ctx = make_ctx()
    meta = {
        **ctx.candidate_bundle.metadata,
        "features": [*ctx.candidate_bundle.metadata["features"], "ghost"],
    }
    ctx.candidate_bundle = dataclasses.replace(ctx.candidate_bundle, metadata=meta)
    check = check_feature_schema(ctx)
    assert not check.passed
    assert "ghost" in check.details


def test_schema_fails_when_the_preprocessor_disagrees_with_metadata(make_ctx) -> None:
    ctx = make_ctx()
    pre = dataclasses.replace(
        ctx.candidate_bundle.preprocessor, features=ctx.candidate_bundle.preprocessor.features[:-1]
    )
    ctx.candidate_bundle = dataclasses.replace(ctx.candidate_bundle, preprocessor=pre)
    check = check_feature_schema(ctx)
    assert not check.passed
    assert "preprocessor feature list differs" in check.details


def test_schema_fails_when_encoders_are_missing(make_ctx) -> None:
    ctx = make_ctx()
    pre = dataclasses.replace(ctx.candidate_bundle.preprocessor, categories={})
    ctx.candidate_bundle = dataclasses.replace(ctx.candidate_bundle, preprocessor=pre)
    check = check_feature_schema(ctx)
    assert not check.passed
    assert "encoders cover" in check.details


def test_schema_fails_for_a_wrong_dtype(make_ctx) -> None:
    ctx = make_ctx()
    broken = ctx.features.copy()
    broken["C1"] = "not a number"
    ctx.features = broken
    check = check_feature_schema(ctx)
    assert not check.passed
    assert "C1" in check.details


def test_schema_fails_for_a_different_order_of_the_full_feature_set(make_ctx) -> None:
    ctx = make_ctx()
    features = list(ctx.candidate_bundle.metadata["features"])
    meta = {**ctx.candidate_bundle.metadata, "features": features[::-1]}
    pre = dataclasses.replace(ctx.candidate_bundle.preprocessor, features=features[::-1])
    ctx.candidate_bundle = dataclasses.replace(
        ctx.candidate_bundle, metadata=meta, preprocessor=pre
    )
    check = check_feature_schema(ctx)
    assert not check.passed
    assert "different order" in check.details


# check_feature_parity


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_parity_passes_on_the_real_feature_module(make_ctx, version: str) -> None:
    check = check_feature_parity(make_ctx(candidate=version, champion=None))
    assert check.passed, check.details
    assert check.name == "feature_parity"
    assert "identical" in check.details


def test_parity_fails_with_a_clear_message_when_the_online_path_is_broken(make_ctx) -> None:
    check = check_feature_parity(make_ctx(feature_fn=_skewed_online_path))
    assert not check.passed
    assert check.severity == "blocker"
    assert "feature values differ" in check.details
    assert "txn_count_24h" in check.details
    assert "rows differ" in check.details


def test_parity_uses_the_configured_sample_size(make_ctx) -> None:
    ctx = make_ctx()
    ctx.cfg = ctx.cfg.model_copy(
        update={"release": ctx.cfg.release.model_copy(update={"parity_sample_size": 40})}
    )
    assert "40 validation rows" in check_feature_parity(ctx).details
