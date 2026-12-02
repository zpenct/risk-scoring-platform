"""Feature matrix construction. Fitted on training rows only.

Categorical columns become ordinal codes: ``-2`` for a missing value, ``-1`` for a category
that was not seen in training, ``0..k-1`` for the training categories (sorted).

Two modes:

* ``"tree"``: numeric NaN stays NaN (LightGBM handles it).
* ``"linear"``: numeric NaN is replaced by the training median, a 0/1 indicator column is added
  for numeric columns that had missing values in training, and every column is standardized
  with the training mean and standard deviation (logistic regression).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

import numpy as np
import pandas as pd

from riskplat.data import schema

MISSING_CODE = -2
UNKNOWN_CODE = -1
MISSING_INDICATOR_SUFFIX = "__missing"

Mode = Literal["tree", "linear"]


@dataclass
class Preprocessor:
    """Fitted transformation from a feature DataFrame to a float matrix."""

    features: list[str]
    mode: Mode
    categories: dict[str, list[str]]
    medians: dict[str, float] = field(default_factory=dict)
    indicator_columns: list[str] = field(default_factory=list)
    means: dict[str, float] = field(default_factory=dict)
    stds: dict[str, float] = field(default_factory=dict)

    @property
    def feature_names(self) -> list[str]:
        """Names of the output columns, in order."""
        if self.mode == "linear":
            return self.features + [c + MISSING_INDICATOR_SUFFIX for c in self.indicator_columns]
        return list(self.features)

    def _encode(self, series: pd.Series, categories: list[str]) -> np.ndarray:
        mapping = {category: code for code, category in enumerate(categories)}
        missing = series.isna().to_numpy()
        mapped = pd.to_numeric(series.astype("object").map(mapping), errors="coerce").to_numpy()
        codes = np.where(np.isnan(mapped), UNKNOWN_CODE, mapped)
        return np.where(missing, MISSING_CODE, codes).astype("float64")

    def _base_columns(self, df: pd.DataFrame) -> dict[str, np.ndarray]:
        missing = [c for c in self.features if c not in df.columns]
        if missing:
            raise ValueError(f"Missing feature columns: {missing}")
        columns: dict[str, np.ndarray] = {}
        for name in self.features:
            if name in self.categories:
                columns[name] = self._encode(df[name], self.categories[name])
            else:
                columns[name] = pd.to_numeric(df[name]).to_numpy(dtype="float64")
        return columns

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        """Return a float64 matrix with one row per row of ``df`` and ``feature_names`` columns.

        Categories unseen in training map to ``-1`` and missing values to ``-2`` instead of
        raising.
        """
        columns = self._base_columns(df)
        if self.mode == "tree":
            return np.column_stack([columns[name] for name in self.features])

        output = []
        for name in self.features:
            values = columns[name]
            if name not in self.categories:
                values = np.where(np.isnan(values), self.medians[name], values)
            output.append((values - self.means[name]) / self.stds[name])
        for name in self.indicator_columns:
            output.append(np.isnan(columns[name]).astype("float64"))
        return np.column_stack(output)


def fit_preprocessor(
    train_df: pd.DataFrame, features: list[str], mode: Mode = "tree"
) -> Preprocessor:
    """Fit encoders (and, in linear mode, medians and scaling) on ``train_df`` only.

    Pass only training rows. Nothing from validation or test data may reach this function.
    """
    missing = [c for c in features if c not in train_df.columns]
    if missing:
        raise ValueError(f"Missing feature columns: {missing}")
    if mode not in ("tree", "linear"):
        raise ValueError(f"mode must be 'tree' or 'linear', got {mode!r}")

    categorical = [c for c in features if c in schema.CATEGORICAL_COLUMNS]
    categories = {name: sorted(set(train_df[name].dropna().astype(str))) for name in categorical}
    preprocessor = Preprocessor(features=list(features), mode=mode, categories=categories)
    if mode == "tree":
        return preprocessor

    raw = preprocessor._base_columns(train_df)
    for name in features:
        values = raw[name]
        if name not in categories:
            observed = values[~np.isnan(values)]
            median = float(np.median(observed)) if len(observed) else 0.0
            preprocessor.medians[name] = median
            if np.isnan(values).any():
                preprocessor.indicator_columns.append(name)
            values = np.where(np.isnan(values), median, values)
        std = float(values.std())
        preprocessor.means[name] = float(values.mean())
        preprocessor.stds[name] = std if std > 0 else 1.0
    return preprocessor
