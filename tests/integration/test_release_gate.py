"""The full gate on the default checks: good candidate passes, bad candidates are rejected."""

import shutil
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from riskplat.calendar import day_index_series, split_for_day_series
from riskplat.features import MODEL_FEATURES, compute_features
from riskplat.models.preprocess import fit_preprocessor
from riskplat.models.registry import save_model
from riskplat.models.threshold import select_threshold
from riskplat.models.train import COST_FP, build_estimator
from riskplat.release import gate as gate_module
from riskplat.release.checks import DEFAULT_CHECKS
from riskplat.release.gate import GateResult, run_gate

EXPECTED_CHECKS = [
    "data_source_consistent",
    "feature_schema",
    "feature_parity",
    "not_worse_than_champion",
    "cost_improvement",
    "threshold_valid",
    "distribution_match",
    "label_shuffle",
    "time_vs_random_split",
    "no_future_features",
]


def _label_leaking_features(df: pd.DataFrame, history=None) -> pd.DataFrame:
    out = compute_features(df, history)
    out["leaky"] = df["isFraud"].to_numpy()  # information from the future: the label itself
    return out


def _register_candidate(
    world,
    models_dir: Path,
    version: str,
    feature_fn: Callable[..., pd.DataFrame] = compute_features,
    extra_features: tuple[str, ...] = (),
    shuffle_labels: bool = False,
) -> None:
    """Train a LightGBM candidate the way train.py does, but with a chosen defect."""
    cfg, raw = world.cfg, world.raw
    features = feature_fn(raw)
    labels = raw["isFraud"].astype("int64")
    split = split_for_day_series(day_index_series(raw["TransactionDT"]), cfg)
    train, val = split == "train", split == "val"
    names = [*MODEL_FEATURES, *extra_features]

    y_train = labels[train].to_numpy()
    if shuffle_labels:
        y_train = np.random.default_rng(1).permutation(y_train)
    preprocessor = fit_preprocessor(features[train], names, mode="tree")
    model = build_estimator("lightgbm", fast=True)
    model.fit(preprocessor.transform(features[train]), y_train)

    val_scores = model.predict_proba(preprocessor.transform(features[val]))[:, 1]
    threshold = select_threshold(labels[val], val_scores, cfg.cost_ratio * COST_FP, COST_FP)
    metadata = {
        "version": version,
        "model_type": "lightgbm",
        "features": names,
        "threshold": threshold,
        "threshold_selected_on": "val",
        "cost_ratio": cfg.cost_ratio,
        "data_source": cfg.data_source,
    }
    save_model(version, {"model": model, "preprocessor": preprocessor}, metadata, models_dir)


@pytest.fixture
def world(small_world, tmp_path):
    """The small world with its own copy of the models, so tests can add candidates."""
    copy = tmp_path / "models"
    shutil.copytree(small_world.models_dir, copy)
    release = small_world.cfg.release.model_copy(
        update={"parity_sample_size": 100, "distribution_sample_size": 300}
    )  # smaller online samples keep these tests fast
    cfg = small_world.cfg.model_copy(update={"root": tmp_path, "release": release})
    return type(small_world)(cfg=cfg, raw=small_world.raw, models_dir=copy)


def _gate(world, candidate: str, **kwargs) -> GateResult:
    return run_gate(
        candidate, "v1", world.cfg, raw=world.raw, models_dir=world.models_dir, **kwargs
    )


def _failed_names(result: GateResult) -> list[str]:
    return [c.name for c in result.failed_blockers]


def test_default_checks_are_the_documented_ten() -> None:
    assert [fn.__name__.removeprefix("check_") for fn in DEFAULT_CHECKS] == EXPECTED_CHECKS


def test_good_candidate_passes_and_a_report_is_written(world) -> None:
    result = _gate(world, "v2")
    assert result.exit_code == 0, [(c.name, c.details) for c in result.failed_blockers]
    assert [c.name for c in result.checks] == EXPECTED_CHECKS
    assert not any(c.skipped for c in result.checks)
    assert result.report_path is not None and result.report_path.name == "v2-vs-v1.md"
    text = result.report_path.read_text(encoding="utf-8")
    assert "**Verdict: PASS**" in text
    for name in EXPECTED_CHECKS:
        assert name in text


def test_candidate_with_a_label_derived_feature_is_rejected(world) -> None:
    _register_candidate(
        world,
        world.models_dir,
        "v3",
        feature_fn=_label_leaking_features,
        extra_features=("leaky",),
    )
    result = _gate(world, "v3", feature_fn=_label_leaking_features)
    assert result.exit_code == 1
    assert "no_future_features" in _failed_names(result)
    leak = next(c for c in result.checks if c.name == "no_future_features")
    assert "leaky" in leak.details
    text = result.report_path.read_text(encoding="utf-8")
    assert "**Verdict: FAIL**" in text
    assert "label leak" in text


def test_degraded_candidate_is_rejected(world) -> None:
    _register_candidate(world, world.models_dir, "v4", shuffle_labels=True)
    result = _gate(world, "v4")
    assert result.exit_code == 1
    failed = _failed_names(result)
    assert "not_worse_than_champion" in failed
    assert "cost_improvement" in failed
    assert "**Verdict: FAIL**" in result.report_path.read_text(encoding="utf-8")


def test_first_release_skips_comparisons_and_still_passes(world) -> None:
    result = run_gate("v2", None, world.cfg, raw=world.raw, models_dir=world.models_dir)
    assert result.exit_code == 0
    skipped = [c.name for c in result.checks if c.skipped]
    assert skipped == ["not_worse_than_champion", "cost_improvement"]
    assert result.report_path.name == "v2-vs-none.md"


def test_cli_exit_codes(world, monkeypatch: pytest.MonkeyPatch) -> None:
    _register_candidate(world, world.models_dir, "v4", shuffle_labels=True)
    monkeypatch.setattr(gate_module, "load_config", lambda: world.cfg)
    monkeypatch.setattr(gate_module, "load_transactions", lambda cfg: world.raw)
    assert gate_module.main(["--candidate", "v2", "--champion", "v1"]) == 0
    assert gate_module.main(["--candidate", "v4", "--champion", "v1"]) == 1
    assert gate_module.main(["--candidate", "v99", "--champion", "v1"]) == 1
