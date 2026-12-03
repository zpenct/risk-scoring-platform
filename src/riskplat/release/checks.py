"""Release gate checks. Each check takes a ``GateContext`` and returns a ``Check``."""

from __future__ import annotations

import numpy as np
import pandas as pd

from riskplat.data import schema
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


def check_feature_parity(ctx: GateContext) -> Check:
    """Batch and online feature paths give identical features and model inputs."""
    name = "feature_parity"
    val_index = ctx.features.index[ctx.rows("val").to_numpy()]
    n = min(ctx.cfg.release.parity_sample_size, len(val_index))
    sample = np.random.default_rng(SAMPLE_SEED).choice(len(val_index), size=n, replace=False)
    labels = val_index[np.sort(sample)]

    batch = ctx.features.loc[labels]
    card_rows = ctx.features.groupby("card_uid", sort=False).indices
    dt = ctx.raw[schema.TIME_COLUMN].to_numpy()
    amount = ctx.raw["TransactionAmt"].to_numpy()
    online_rows = []
    for label in labels:
        row = ctx.raw.loc[[label]]
        uid = batch.at[label, "card_uid"]
        history = _history_for_row(card_rows[uid], dt, amount, uid, row[schema.TIME_COLUMN].iloc[0])
        online_rows.append(ctx.feature_fn(row, history=history))
    online = pd.concat(online_rows)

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


# Checks run by `make validate`, in this order. Later tasks append to this list.
DEFAULT_CHECKS: list[CheckFn] = [check_feature_schema, check_feature_parity]
