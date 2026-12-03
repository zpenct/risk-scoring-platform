"""Release gate checks. Each check takes a ``GateContext`` and returns a ``Check``."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from riskplat.data import schema
from riskplat.models.evaluate import pr_auc
from riskplat.models.preprocess import fit_preprocessor
from riskplat.models.train import PREPROCESSOR_MODE, build_estimator
from riskplat.release.gate import Check, CheckFn, GateContext

SAMPLE_SEED = 0
MAX_LISTED = 5  # how many offending names or rows a failure message lists


def _listed(items: list[str]) -> str:
    shown = ", ".join(items[:MAX_LISTED])
    return shown + (f" (+{len(items) - MAX_LISTED} more)" if len(items) > MAX_LISTED else "")


def check_feature_schema(ctx: GateContext) -> Check:
    """The candidate's stored features exist in the feature module output and its encoders work."""
    name = "feature_schema"
    bundle = ctx.candidate_bundle
    stored: list[str] = list(bundle.metadata.get("features", []))
    produced = [c for c in ctx.features.columns if c != "card_uid"]
    problems: list[str] = []

    if not stored:
        problems.append("metadata has no feature list")
    if len(set(stored)) != len(stored):
        problems.append("feature list has duplicates")
    unknown = [f for f in stored if f not in produced]
    if unknown:
        problems.append(f"features not produced by the feature module: {_listed(unknown)}")
    if not unknown and set(stored) == set(produced) and stored != produced:
        problems.append("same features as the feature module but in a different order")

    pre = bundle.preprocessor
    if list(pre.features) != stored:
        problems.append("preprocessor feature list differs from metadata")
    expected_categorical = sorted(f for f in stored if f in schema.CATEGORICAL_COLUMNS)
    if sorted(pre.categories) != expected_categorical:
        problems.append(
            f"encoders cover {sorted(pre.categories)} but the categorical features are "
            f"{expected_categorical}"
        )

    bad_types = []
    for feature in (f for f in stored if f in produced):
        column = ctx.features[feature]
        if feature in schema.CATEGORICAL_COLUMNS:
            ok = pd.api.types.is_string_dtype(column) or column.isna().all()
        else:
            ok = pd.api.types.is_numeric_dtype(column) and not pd.api.types.is_bool_dtype(column)
        if not ok:
            bad_types.append(f"{feature} ({column.dtype})")
    if bad_types:
        problems.append(f"unexpected dtypes: {_listed(bad_types)}")

    if not problems:
        try:
            matrix = pre.transform(ctx.features.head(200))
            if matrix.shape[1] != len(pre.feature_names):
                problems.append("preprocessor output width differs from its feature names")
        except Exception as exc:
            problems.append(f"preprocessor cannot transform feature rows: {exc}")

    if problems:
        return Check(name, False, "; ".join(problems))
    kind = "all" if set(stored) == set(produced) else f"{len(stored)} of {len(produced)}"
    return Check(name, True, f"{kind} features match the feature module; encoders present")


def _history_for_row(
    positions: np.ndarray, dt: np.ndarray, amount: np.ndarray, uid: str, t: float
) -> dict[str, list[tuple[float, float]]]:
    """Events of the card strictly before ``t``, as the online path would read them."""
    earlier = positions[dt[positions] < t]
    return {uid: list(zip(dt[earlier], amount[earlier], strict=True))}


def _serving_path_features(ctx: GateContext, labels: pd.Index) -> pd.DataFrame:
    """Features of the given rows computed one by one the way the online path does.

    Each row is scored with only the card's earlier events as history.
    """
    card_rows = ctx.features.groupby("card_uid", sort=False).indices
    dt = ctx.raw[schema.TIME_COLUMN].to_numpy()
    amount = ctx.raw["TransactionAmt"].to_numpy()
    rows = []
    for label in labels:
        row = ctx.raw.loc[[label]]
        uid = ctx.features.at[label, "card_uid"]
        history = _history_for_row(card_rows[uid], dt, amount, uid, row[schema.TIME_COLUMN].iloc[0])
        rows.append(ctx.feature_fn(row, history=history))
    return pd.concat(rows)


def check_feature_parity(ctx: GateContext) -> Check:
    """Batch and online feature paths give identical features and model inputs."""
    name = "feature_parity"
    val_index = ctx.features.index[ctx.rows("val").to_numpy()]
    n = min(ctx.cfg.release.parity_sample_size, len(val_index))
    sample = np.random.default_rng(SAMPLE_SEED).choice(len(val_index), size=n, replace=False)
    labels = val_index[np.sort(sample)]

    batch = ctx.features.loc[labels]
    online = _serving_path_features(ctx, labels)

    problems: list[str] = []
    if list(online.columns) != list(batch.columns):
        problems.append("online and batch outputs have different columns")
    else:
        mismatched = []
        for column in batch.columns:
            same = (batch[column] == online[column]) | (
                batch[column].isna() & online[column].isna()
            )
            if not same.all():
                mismatched.append(f"{column} ({int((~same).sum())} of {n} rows differ)")
        if mismatched:
            problems.append(f"feature values differ: {_listed(mismatched)}")
        else:
            pre = ctx.candidate_bundle.preprocessor
            if not np.array_equal(pre.transform(batch), pre.transform(online), equal_nan=True):
                problems.append("model input matrices differ after preprocessing")

    if problems:
        return Check(name, False, "; ".join(problems))
    return Check(name, True, f"{n} validation rows: features and model inputs identical")


def check_data_source_consistent(ctx: GateContext) -> Check:
    """The gate runs on the same kind of data (real or synthetic) the models were trained on."""
    name = "data_source_consistent"
    mismatches = []
    for version in (ctx.candidate, ctx.champion):
        if version is None or (version == ctx.champion and ctx.champion_bundle is None):
            continue
        trained_on = ctx.bundle(version).metadata.get("data_source")
        if trained_on != ctx.cfg.data_source:
            mismatches.append(f"{version} trained on {trained_on}")
    if mismatches:
        return Check(
            name,
            False,
            f"gate data source is {ctx.cfg.data_source} but " + ", ".join(mismatches),
        )
    return Check(name, True, f"models and gate both use {ctx.cfg.data_source} data")


def _no_champion(name: str, ctx: GateContext) -> Check | None:
    """A skipped check when there is nothing to compare with (first release or same model)."""
    if ctx.champion is None:
        return Check(name, True, "skipped: no champion (first release)", skipped=True)
    if ctx.champion_bundle is None:
        return Check(name, True, f"skipped: {ctx.candidate} is the champion", skipped=True)
    return None


def check_not_worse_than_champion(ctx: GateContext) -> Check:
    """Candidate PR-AUC is not below the champion's (minus tolerance) on validation and test."""
    name = "not_worse_than_champion"
    if (skipped := _no_champion(name, ctx)) is not None:
        return skipped
    tolerance = ctx.cfg.release.pr_auc_tolerance
    parts, failed = [], []
    for split in ("val", "test"):
        candidate = ctx.metrics(ctx.candidate, split)["pr_auc"]
        champion = ctx.metrics(ctx.champion, split)["pr_auc"]
        parts.append(f"{split} {candidate:.4f} vs {champion:.4f}")
        if candidate < champion - tolerance:
            failed.append(split)
    details = f"PR-AUC {ctx.candidate} vs {ctx.champion}: " + ", ".join(parts)
    details += f" (tolerance {tolerance:g})"
    if failed:
        return Check(name, False, details + f"; worse on {', '.join(failed)}")
    return Check(name, True, details)


def check_cost_improvement(ctx: GateContext) -> Check:
    """Candidate expected cost on test is lower than the champion's, each at its own threshold."""
    name = "cost_improvement"
    if (skipped := _no_champion(name, ctx)) is not None:
        return skipped
    costs = {}
    for version in (ctx.candidate, ctx.champion):
        cost = ctx.metrics(version, "test").get("expected_cost")
        if cost is None:
            return Check(
                name, False, f"{version} has no stored threshold, so no cost can be computed"
            )
        costs[version] = cost
    details = (
        f"test expected cost {ctx.candidate} {costs[ctx.candidate]:.1f} vs "
        f"{ctx.champion} {costs[ctx.champion]:.1f} (cost ratio {ctx.cfg.cost_ratio:g}:1)"
    )
    return Check(name, costs[ctx.candidate] < costs[ctx.champion], details)


def check_threshold_valid(ctx: GateContext) -> Check:
    """Threshold exists, lies in (0, 1), was chosen on validation, and flags a sane share."""
    name = "threshold_valid"
    meta = ctx.candidate_bundle.metadata
    threshold = meta.get("threshold")
    problems: list[str] = []
    if not isinstance(threshold, int | float):
        return Check(name, False, "metadata has no threshold")
    if not 0.0 < threshold < 1.0:
        problems.append(f"threshold {threshold:.4f} is outside (0, 1)")
    if meta.get("threshold_selected_on") != "val":
        problems.append(
            f"threshold_selected_on is {meta.get('threshold_selected_on')!r}, expected 'val'"
        )
    alert_rate = float((ctx.scores(ctx.candidate, "val") >= threshold).mean())
    low, high = ctx.cfg.release.alert_rate_min, ctx.cfg.release.alert_rate_max
    if not low <= alert_rate <= high:
        problems.append(f"validation alert rate {alert_rate:.2%} is outside {low:.1%}-{high:.0%}")
    if problems:
        return Check(name, False, "; ".join(problems))
    return Check(
        name,
        True,
        f"threshold {threshold:.4f} chosen on val; validation alert rate {alert_rate:.2%} "
        f"(band {low:.1%}-{high:.0%})",
    )


# PSI (population stability index). Monitored features follow docs/ARCHITECTURE.md section 9.
MONITORED_FEATURES = [
    "TransactionAmt",
    "txn_count_24h",
    "amt_ratio_to_card_mean",
    "C1",
    "C13",
    "D1",
    "ProductCD",
]
PSI_BINS = 10
PSI_EPSILON = 1e-6


def psi_value(reference: pd.Series, actual: pd.Series) -> float:
    """PSI of ``actual`` against ``reference``: sum((a - e) * ln(a / e)) over bins.

    Numeric columns use quantile bins of the reference (NaN ignored); text columns use the
    category shares. Empty bins get a small epsilon so the result is always finite.
    """
    reference, actual = reference.dropna(), actual.dropna()
    if reference.empty or actual.empty:
        raise ValueError("PSI needs at least one non-missing value on each side")
    if pd.api.types.is_numeric_dtype(reference):
        inner = np.unique(np.quantile(reference, np.linspace(0, 1, PSI_BINS + 1)[1:-1]))
        edges = np.concatenate([[-np.inf], inner, [np.inf]])
        expected = np.histogram(reference, bins=edges)[0] / len(reference)
        observed = np.histogram(actual, bins=edges)[0] / len(actual)
    else:
        categories = sorted(set(reference.astype(str)) | set(actual.astype(str)))
        expected = reference.astype(str).value_counts(normalize=True).reindex(categories).fillna(0)
        observed = actual.astype(str).value_counts(normalize=True).reindex(categories).fillna(0)
        expected, observed = expected.to_numpy(), observed.to_numpy()
    expected = np.maximum(expected, PSI_EPSILON)
    observed = np.maximum(observed, PSI_EPSILON)
    return float(np.sum((observed - expected) * np.log(observed / expected)))


def check_distribution_match(ctx: GateContext) -> Check:
    """Serving-path features on validation resemble the training distribution (PSI).

    PSI above the drift warn threshold is a warning; above the critical threshold it blocks.
    """
    name = "distribution_match"
    val_index = ctx.features.index[ctx.rows("val").to_numpy()]
    n = min(ctx.cfg.release.distribution_sample_size, len(val_index))
    sample = np.random.default_rng(SAMPLE_SEED).choice(len(val_index), size=n, replace=False)
    serving = _serving_path_features(ctx, val_index[np.sort(sample)])
    train = ctx.features[ctx.rows("train")]

    warn, critical = ctx.cfg.drift.warn_threshold, ctx.cfg.drift.critical_threshold
    values = {f: psi_value(train[f], serving[f]) for f in MONITORED_FEATURES if f in train}
    worst_feature = max(values, key=values.get)
    worst = values[worst_feature]
    listing = ", ".join(f"{f}={v:.3f}" for f, v in values.items())
    details = (
        f"PSI train vs {n} serving-path validation rows: {listing} "
        f"(warn {warn:g}, block {critical:g})"
    )
    if worst > critical:
        return Check(name, False, details + f"; {worst_feature} is above the block level")
    if worst > warn:
        return Check(
            name, False, details + f"; {worst_feature} is above the warn level", severity="warning"
        )
    return Check(name, True, details)


def _fit_fast_scorer(ctx: GateContext, train_rows: pd.Index, labels: np.ndarray):
    """Fit a cheap model of the candidate's type and features; return ``score(frame)``."""
    meta = ctx.candidate_bundle.metadata
    features = list(meta["features"])
    preprocessor = fit_preprocessor(
        ctx.features.loc[train_rows], features, PREPROCESSOR_MODE[meta["model_type"]]
    )
    model = build_estimator(meta["model_type"], fast=True)
    model.fit(preprocessor.transform(ctx.features.loc[train_rows]), labels)
    return lambda frame: model.predict_proba(preprocessor.transform(frame))[:, 1]


def check_label_shuffle(ctx: GateContext) -> Check:
    """A model trained on shuffled labels must score at chance on validation.

    Retrains a fast version of the candidate on the training rows with the labels permuted.
    Validation PR-AUC should be close to the validation base rate. A much higher value means
    the validation score does not depend on what was learned from training labels, which points
    to a broken split or leaked evaluation data.
    """
    name = "label_shuffle"
    train_rows = ctx.features.index[ctx.rows("train").to_numpy()]
    val_rows = ctx.features.index[ctx.rows("val").to_numpy()]
    shuffled = np.random.default_rng(SAMPLE_SEED).permutation(ctx.labels.loc[train_rows].to_numpy())
    score = _fit_fast_scorer(ctx, train_rows, shuffled)

    y_val = ctx.labels.loc[val_rows]
    achieved = pr_auc(y_val, score(ctx.features.loc[val_rows]))
    base_rate = float(y_val.mean())
    margin = ctx.cfg.release.shuffle_margin
    details = (
        f"PR-AUC with shuffled training labels {achieved:.4f} vs validation base rate "
        f"{base_rate:.4f} (allowed +{margin:g})"
    )
    if achieved > base_rate + margin:
        return Check(name, False, details + "; far above chance, suspect leakage")
    return Check(name, True, details)


def check_time_vs_random_split(ctx: GateContext) -> Check:
    """Informational: how much a random split would flatter the model compared with time.

    Trains the same fast model once on the time split and once on a random split with the same
    sizes (pooling train and validation days). A much higher random-split PR-AUC is only a
    warning; it shows why time-based evaluation is used.
    """
    name = "time_vs_random_split"
    time_train = ctx.features.index[ctx.rows("train").to_numpy()]
    time_val = ctx.features.index[ctx.rows("val").to_numpy()]
    labels = ctx.labels

    score = _fit_fast_scorer(ctx, time_train, labels.loc[time_train].to_numpy())
    time_ap = pr_auc(labels.loc[time_val], score(ctx.features.loc[time_val]))

    pool = time_train.append(time_val)
    shuffled = pool[np.random.default_rng(SAMPLE_SEED).permutation(len(pool))]
    random_train, random_test = shuffled[: len(time_train)], shuffled[len(time_train) :]
    score = _fit_fast_scorer(ctx, random_train, labels.loc[random_train].to_numpy())
    random_ap = pr_auc(labels.loc[random_test], score(ctx.features.loc[random_test]))

    margin = ctx.cfg.release.random_split_margin
    details = (
        f"fast model PR-AUC: time split {time_ap:.4f}, random split {random_ap:.4f} "
        f"(difference {random_ap - time_ap:+.4f}, warn above +{margin:g})"
    )
    if random_ap - time_ap > margin:
        return Check(
            name,
            False,
            details + "; a random split would overstate quality",
            severity="warning",
        )
    return Check(name, True, details, severity="warning")


def _leak_scores(ctx: GateContext, features: list[str]) -> dict[str, float]:
    """How well each feature alone separates fraud (ROC AUC folded to 0.5-1) on train + val."""
    rows = ctx.features.index[(ctx.rows("train") | ctx.rows("val")).to_numpy()]
    y = ctx.labels.loc[rows]
    scores: dict[str, float] = {}
    for feature in features:
        column = ctx.features.loc[rows, feature]
        if feature in schema.CATEGORICAL_COLUMNS:
            # Few categories, so the per-category fraud rate is a fair single-feature score.
            values = y.groupby(column.fillna("<missing>")).transform("mean")
        else:
            values = column.fillna(column.min() - 1.0)
        auc = roc_auc_score(y, values)
        scores[feature] = float(max(auc, 1.0 - auc))
    return scores


def _differing_columns(a: pd.DataFrame, b: pd.DataFrame) -> list[str]:
    return [c for c in a.columns if not ((a[c] == b[c]) | (a[c].isna() & b[c].isna())).all()]


def check_no_future_features(ctx: GateContext) -> Check:
    """No feature carries the label or information from after the transaction.

    1. Label leak: no single feature may separate fraud almost perfectly (ROC AUC above the
       configured threshold). A column derived from the label does.
    2. Future rows: features of rows up to a cut time must be identical when computed on the
       data truncated at that time, so later rows cannot influence earlier features.
    """
    name = "no_future_features"
    features = list(ctx.candidate_bundle.metadata["features"])
    problems: list[str] = []

    leak = _leak_scores(ctx, features)
    limit = ctx.cfg.release.leak_auc_threshold
    leaking = sorted((f for f, s in leak.items() if s >= limit), key=leak.get, reverse=True)
    if leaking:
        problems.append(
            "features that almost perfectly separate fraud (label leak): "
            + _listed([f"{f} AUC {leak[f]:.3f}" for f in leaking])
        )

    cuts = ctx.cfg.release.future_check_cuts
    val_times = ctx.raw.loc[ctx.rows("val"), schema.TIME_COLUMN]
    cut_times = np.quantile(val_times, [(i + 1) / (cuts + 1) for i in range(cuts)])
    depend_on_future: set[str] = set()
    for cut in cut_times:
        prefix = ctx.raw[ctx.raw[schema.TIME_COLUMN] <= cut]
        truncated = ctx.feature_fn(prefix)
        depend_on_future.update(_differing_columns(truncated, ctx.features.loc[prefix.index]))
    if depend_on_future:
        problems.append(
            "features change when later rows are removed (they use the future): "
            + _listed(sorted(depend_on_future))
        )

    if problems:
        return Check(name, False, "; ".join(problems))
    best = max(leak, key=leak.get)
    return Check(
        name,
        True,
        f"strongest single feature {best} has AUC {leak[best]:.3f} (leak limit {limit:g}); "
        f"features identical on data cut at {cuts} points",
    )


# Checks run by `make validate`, in this order.
DEFAULT_CHECKS: list[CheckFn] = [
    check_data_source_consistent,
    check_feature_schema,
    check_feature_parity,
    check_not_worse_than_champion,
    check_cost_improvement,
    check_threshold_valid,
    check_distribution_match,
    check_label_shuffle,
    check_time_vs_random_split,
    check_no_future_features,
]
