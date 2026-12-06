"""Train the previous model (v1) and the candidate (v2) on a time-based split.

v1: logistic regression on ``V1_FEATURES``. v2: LightGBM on ``MODEL_FEATURES`` with early
stopping on the validation split. Parameters are fixed and not tuned (decision D6).
Training uses day_index 0-119 only for fitting; validation 120-149 for early stopping.
"""

from __future__ import annotations

import argparse
import logging
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import lightgbm as lgb
import pandas as pd
from sklearn.linear_model import LogisticRegression

from riskplat.calendar import day_index_series, split_for_day_series
from riskplat.config import Config, load_config
from riskplat.data import schema
from riskplat.data.ingest import load_transactions
from riskplat.drift.psi import build_reference_stats
from riskplat.features import MODEL_FEATURES, V1_FEATURES, compute_features
from riskplat.models.evaluate import evaluate_scores
from riskplat.models.preprocess import Preprocessor, fit_preprocessor
from riskplat.models.registry import ModelBundle, save_model, set_current, write_reference_stats
from riskplat.models.threshold import cost_curve, plot_cost_curve, select_threshold

logger = logging.getLogger(__name__)

RANDOM_SEED = 42
EARLY_STOPPING_ROUNDS = 50
LOGISTIC_PARAMS: dict[str, Any] = {"C": 1.0, "max_iter": 1000, "random_state": RANDOM_SEED}
LIGHTGBM_PARAMS: dict[str, Any] = {
    # Upper limit only: early stopping on validation decides the real number of trees. If
    # training ever stops exactly here, train_all logs a warning (the limit is holding it back).
    "n_estimators": 3000,
    "learning_rate": 0.05,
    "num_leaves": 31,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "random_state": RANDOM_SEED,
    "deterministic": True,
    "force_row_wise": True,
    "n_jobs": 1,
    "verbose": -1,
}
# Cheaper settings used by the release gate for sanity retrains (shuffled labels, split comparison).
FAST_LIGHTGBM_PARAMS: dict[str, Any] = {
    **LIGHTGBM_PARAMS,
    "n_estimators": 100,
    "learning_rate": 0.1,
}
PREPROCESSOR_MODE = {"logistic_regression": "linear", "lightgbm": "tree"}
INITIAL_CURRENT = "v1"
COST_FP = 1.0  # cost of one false positive; a false negative costs cost_ratio times this


def build_estimator(model_type: str, *, fast: bool = False) -> Any:
    """Unfitted estimator for a ``model_type`` from model metadata.

    ``fast=True`` returns a cheaper LightGBM (100 trees, no early stopping) for sanity checks.
    """
    if model_type == "logistic_regression":
        return LogisticRegression(**LOGISTIC_PARAMS)
    if model_type == "lightgbm":
        return lgb.LGBMClassifier(**(FAST_LIGHTGBM_PARAMS if fast else LIGHTGBM_PARAMS))
    raise ValueError(f"Unknown model_type {model_type!r}")


def git_sha(root: Path) -> str:
    """Current commit hash, or ``"unknown"`` outside a git checkout."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return result.stdout.strip() or "unknown"


def prepare_dataset(raw: pd.DataFrame, cfg: Config) -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    """Return ``(features, labels, split)`` for every row of ``raw``.

    Features come from the shared module in batch mode. ``split`` is ``"train"``, ``"val"`` or
    ``"test"`` by ``day_index``; a row outside the configured days raises ``ValueError``.
    """
    features = compute_features(raw)
    labels = raw[schema.LABEL_COLUMN].astype("int64")
    split = split_for_day_series(day_index_series(raw[schema.TIME_COLUMN]), cfg)
    for name in ("train", "val", "test"):
        if not (split == name).any():
            raise ValueError(f"The {name} split has no rows; check data and splits config")
    return features, labels, split


def _days(cfg: Config, name: str) -> list[int]:
    s = cfg.splits
    return {
        "train": [s.train_start, s.train_end],
        "val": [s.val_start, s.val_end],
        "test": [s.test_start, s.test_end],
    }[name]


def _metadata(
    version: str, model_type: str, features: list[str], cfg: Config, metrics: dict[str, Any]
) -> dict[str, Any]:
    return {
        "version": version,
        "model_type": model_type,
        "features": features,
        "train_days": _days(cfg, "train"),
        "val_days": _days(cfg, "val"),
        "test_days": _days(cfg, "test"),
        "metrics": metrics,
        "cost_ratio": cfg.cost_ratio,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_sha": git_sha(cfg.root),
        "data_source": cfg.data_source,
        "seed": RANDOM_SEED,
    }


def _finalize(
    version: str,
    model_type: str,
    feature_list: list[str],
    estimator: Any,
    preprocessor: Preprocessor,
    data: tuple[pd.DataFrame, pd.Series, pd.Series],
    cfg: Config,
    models_dir: Path,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Select the threshold on validation, evaluate every split, plot and save the model."""
    features, y, split = data
    bundle = ModelBundle(version, estimator, preprocessor, {})
    scores = {name: bundle.score(features[split == name]) for name in ("train", "val")}
    labels = {name: y[split == name] for name in ("train", "val", "test")}

    # Only training and validation rows are used up to and including threshold selection.
    cost_fp = COST_FP
    cost_fn = cfg.cost_ratio * cost_fp
    threshold = select_threshold(labels["val"], scores["val"], cost_fn, cost_fp)
    metrics = {
        name: evaluate_scores(
            labels[name], scores[name], threshold, cost_fn=cost_fn, cost_fp=cost_fp
        )
        for name in ("train", "val")
    }

    # The test split is scored once, after the threshold is fixed. It never selects anything.
    test_scores = bundle.score(features[split == "test"])
    metrics["test"] = evaluate_scores(
        labels["test"], test_scores, threshold, cost_fn=cost_fn, cost_fp=cost_fp
    )

    thresholds, costs = cost_curve(labels["val"], scores["val"], cost_fn, cost_fp)
    plot_cost_curve(
        thresholds,
        costs,
        threshold,
        cfg.reports_dir / "figures" / f"threshold_{version}.png",
        f"{version}: expected cost vs threshold (FN:FP = {cfg.cost_ratio:g}:1, validation)",
    )

    metadata = _metadata(version, model_type, feature_list, cfg, metrics)
    metadata["threshold"] = threshold
    metadata["threshold_selected_on"] = "val"
    metadata.update(extra or {})
    save_model(version, {"model": estimator, "preprocessor": preprocessor}, metadata, models_dir)
    # Drift reference: the distribution the monitor compares each scored day against.
    write_reference_stats(
        version,
        build_reference_stats(
            features[split == "train"],
            scores["train"],
            version=version,
            source_split="train",
            train_days=_days(cfg, "train"),
            data_source=cfg.data_source,
        ),
        models_dir,
    )
    return metadata


def train_all(
    cfg: Config,
    raw: pd.DataFrame | None = None,
    models_dir: Path | None = None,
    make_current: bool = True,
) -> dict[str, dict[str, Any]]:
    """Train v1 and v2, save them and (by default) point ``CURRENT`` at v1.

    Returns the metadata of each version. ``raw`` defaults to the configured data source and
    ``models_dir`` to ``cfg.models_dir``.
    """
    raw = load_transactions(cfg) if raw is None else raw
    models_dir = cfg.models_dir if models_dir is None else models_dir
    data = prepare_dataset(raw, cfg)
    features, y, split = data
    train, val = split == "train", split == "val"

    results: dict[str, dict[str, Any]] = {}

    # v1: previous model, reduced features, logistic regression.
    linear = fit_preprocessor(features[train], V1_FEATURES, mode="linear")
    v1 = build_estimator("logistic_regression").fit(linear.transform(features[train]), y[train])
    results["v1"] = _finalize(
        "v1", "logistic_regression", V1_FEATURES, v1, linear, data, cfg, models_dir
    )

    # v2: candidate, full features, LightGBM with early stopping on validation.
    tree = fit_preprocessor(features[train], MODEL_FEATURES, mode="tree")
    v2 = build_estimator("lightgbm")
    v2.fit(
        tree.transform(features[train]),
        y[train],
        eval_X=tree.transform(features[val]),
        eval_y=y[val],
        eval_metric="average_precision",
        callbacks=[lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False)],
    )
    n_limit = LIGHTGBM_PARAMS["n_estimators"]
    best_iteration = int(v2.best_iteration_ or n_limit)
    early_stopped = best_iteration < n_limit
    if not early_stopped:
        logger.warning(
            "early_stopping_not_reached version=v2 best_iteration=%d n_estimators=%d "
            "hint=raise n_estimators",
            best_iteration,
            n_limit,
        )
    results["v2"] = _finalize(
        "v2",
        "lightgbm",
        MODEL_FEATURES,
        v2,
        tree,
        data,
        cfg,
        models_dir,
        extra={"best_iteration": best_iteration, "early_stopped": early_stopped},
    )

    if make_current:
        set_current(INITIAL_CURRENT, models_dir)
    for version, metadata in results.items():
        logger.info(
            "model_trained version=%s type=%s threshold=%.4f val_pr_auc=%.4f test_pr_auc=%.4f "
            "test_cost=%.1f test_base_rate=%.4f",
            version,
            metadata["model_type"],
            metadata["threshold"],
            metadata["metrics"]["val"]["pr_auc"],
            metadata["metrics"]["test"]["pr_auc"],
            metadata["metrics"]["test"]["expected_cost"],
            metadata["metrics"]["test"]["fraud_rate"],
        )
    return results


def main(argv: list[str] | None = None) -> int:
    argparse.ArgumentParser(description="Train model versions v1 and v2.").parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    cfg = load_config()
    train_all(cfg)
    logger.info("training_done models_dir=%s current=%s", cfg.models_dir, INITIAL_CURRENT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
