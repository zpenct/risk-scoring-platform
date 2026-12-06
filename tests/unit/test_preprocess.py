from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from riskplat.data.synthetic import generate
from riskplat.features import MODEL_FEATURES, V1_FEATURES, compute_features
from riskplat.models.preprocess import (
    MISSING_CODE,
    UNKNOWN_CODE,
    Preprocessor,
    fit_preprocessor,
)


@pytest.fixture(scope="module")
def frames() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    raw = generate(n_days=30, rows_per_day=100, seed=11)
    features = compute_features(raw)
    day = raw["TransactionDT"] // 86_400
    return features[day < 18], features[(day >= 18) & (day < 24)], features[day >= 24]


def test_fitted_on_train_rows_only(frames) -> None:
    train, val, test = frames
    everything = pd.concat([train, val, test])
    fitted = fit_preprocessor(train, MODEL_FEATURES, mode="linear")

    for column, categories in fitted.categories.items():
        assert categories == sorted(set(train[column].dropna().astype(str)))
    numeric = [c for c in MODEL_FEATURES if c not in fitted.categories]
    for column in numeric:
        assert fitted.medians[column] == pytest.approx(train[column].median(), nan_ok=True) or (
            train[column].isna().all()
        )
    # The statistics differ from those of the full data, so val/test rows were not used.
    assert any(
        fitted.medians[c] != everything[c].median() for c in numeric if train[c].notna().any()
    )


def test_categories_present_only_in_later_data_are_unknown() -> None:
    train = pd.DataFrame({"ProductCD": ["W", "C", "W"], "TransactionAmt": [1.0, 2.0, 3.0]})
    later = pd.DataFrame({"ProductCD": ["W", "S", None], "TransactionAmt": [1.0, 2.0, 3.0]})
    fitted = fit_preprocessor(train, ["ProductCD", "TransactionAmt"])
    assert fitted.categories == {"ProductCD": ["C", "W"]}
    matrix = fitted.transform(later)
    assert matrix[:, 0].tolist() == [1.0, UNKNOWN_CODE, MISSING_CODE]


def test_tree_mode_keeps_numeric_nan(frames) -> None:
    train, val, _ = frames
    fitted = fit_preprocessor(train, MODEL_FEATURES, mode="tree")
    matrix = fitted.transform(val)
    assert matrix.shape == (len(val), len(MODEL_FEATURES))
    assert matrix.dtype == np.float64
    assert np.isnan(matrix[:, MODEL_FEATURES.index("D2")]).any()
    for column in fitted.categories:
        codes = matrix[:, MODEL_FEATURES.index(column)]
        assert not np.isnan(codes).any()
        assert set(np.unique(codes)) <= {MISSING_CODE, UNKNOWN_CODE, *range(20)}


def test_linear_mode_has_no_nan_and_is_standardized_on_train(frames) -> None:
    train, val, _ = frames
    fitted = fit_preprocessor(train, V1_FEATURES, mode="linear")
    on_train = fitted.transform(train)
    assert not np.isnan(on_train).any()
    assert on_train.shape[1] == len(fitted.feature_names)
    base = on_train[:, : len(V1_FEATURES)]
    assert base.mean(axis=0) == pytest.approx(0.0, abs=1e-9)
    assert base.std(axis=0) == pytest.approx(1.0, abs=1e-9)
    assert not np.isnan(fitted.transform(val)).any()


def test_linear_mode_adds_indicators_for_columns_with_missing_values(frames) -> None:
    train, _, _ = frames
    fitted = fit_preprocessor(train, [*V1_FEATURES, "D2", "D3"], mode="linear")
    assert "D2" in fitted.indicator_columns
    assert "D2__missing" in fitted.feature_names
    matrix = fitted.transform(train)
    indicator = matrix[:, fitted.feature_names.index("D2__missing")]
    assert indicator.tolist() == train["D2"].isna().astype(float).tolist()
    assert "TransactionAmt__missing" not in fitted.feature_names


def test_same_output_after_joblib_round_trip(frames, tmp_path: Path) -> None:
    train, val, _ = frames
    for mode in ("tree", "linear"):
        fitted = fit_preprocessor(train, MODEL_FEATURES, mode=mode)
        path = tmp_path / f"{mode}.joblib"
        joblib.dump(fitted, path)
        loaded: Preprocessor = joblib.load(path)
        np.testing.assert_array_equal(fitted.transform(val), loaded.transform(val))
        assert loaded.feature_names == fitted.feature_names


def test_missing_columns_and_bad_mode_rejected(frames) -> None:
    train, _, _ = frames
    with pytest.raises(ValueError, match="Missing feature columns"):
        fit_preprocessor(train.drop(columns=["D1"]), MODEL_FEATURES)
    fitted = fit_preprocessor(train, MODEL_FEATURES)
    with pytest.raises(ValueError, match="Missing feature columns"):
        fitted.transform(train.drop(columns=["C1"]))
    with pytest.raises(ValueError, match="mode"):
        fit_preprocessor(train, MODEL_FEATURES, mode="other")  # type: ignore[arg-type]


def _reference_encode(series: pd.Series, categories: list[str]) -> np.ndarray:
    """The original (slower) encoding, kept to prove the fast one gives the same codes."""
    mapping = {category: code for code, category in enumerate(categories)}
    missing = series.isna().to_numpy()
    mapped = pd.to_numeric(series.astype("object").map(mapping), errors="coerce").to_numpy()
    codes = np.where(np.isnan(mapped), UNKNOWN_CODE, mapped)
    return np.where(missing, MISSING_CODE, codes).astype("float64")


@pytest.mark.parametrize("categories", [["a.com", "b.com", "c.org"], ["x"], []])
def test_encoding_matches_the_reference_implementation(categories: list[str]) -> None:
    values = ["a.com", "b.com", "c.org", "x", "never-seen.net", "A.COM", "", None, np.nan]
    series = pd.Series(np.random.default_rng(1).choice(values, size=500), dtype="str")
    series.iloc[::7] = np.nan
    preprocessor = Preprocessor(features=["v"], mode="tree", categories={"v": categories})
    np.testing.assert_array_equal(
        preprocessor._encode(series, categories), _reference_encode(series, categories)
    )
    one_row = series.iloc[[3]]
    np.testing.assert_array_equal(
        preprocessor._encode(one_row, categories), _reference_encode(one_row, categories)
    )
