from pathlib import Path

import lightgbm as lgb
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from riskplat.data import schema
from riskplat.data.synthetic import generate, main, write_parquet

# Column list from docs/ARCHITECTURE.md section 4.1, written out independently of schema.py.
EXPECTED_COLUMNS = (
    ["TransactionID", "TransactionDT", "isFraud", "TransactionAmt", "ProductCD"]
    + ["card1", "card2", "card3", "card4", "card5", "card6", "addr1", "addr2"]
    + ["P_emaildomain", "R_emaildomain"]
    + [f"C{i}" for i in (1, 2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14)]
    + ["D1", "D2", "D3", "D4", "D10", "D15", "DeviceType"]
)


@pytest.fixture(scope="module")
def full() -> pd.DataFrame:
    return generate()


def _digest(df: pd.DataFrame) -> int:
    return int(pd.util.hash_pandas_object(df, index=True).sum())


def test_schema_matches_architecture() -> None:
    assert sorted(schema.RAW_COLUMNS) == sorted(EXPECTED_COLUMNS)
    assert len(set(schema.RAW_COLUMNS)) == len(schema.RAW_COLUMNS)
    assert set(schema.DTYPES) == set(schema.RAW_COLUMNS)
    feature_columns = set(schema.CATEGORICAL_COLUMNS) | set(schema.NUMERIC_COLUMNS)
    meta = {schema.ID_COLUMN, schema.TIME_COLUMN, schema.LABEL_COLUMN}
    assert feature_columns | meta == set(schema.RAW_COLUMNS)
    assert not feature_columns & meta
    assert not set(schema.CATEGORICAL_COLUMNS) & set(schema.NUMERIC_COLUMNS)


def test_exact_columns_and_dtypes(full: pd.DataFrame) -> None:
    assert list(full.columns) == schema.RAW_COLUMNS
    for name, dtype in schema.DTYPES.items():
        assert str(full[name].dtype) == dtype, name


def test_shape_fraud_rate_and_days(full: pd.DataFrame) -> None:
    assert full.shape == (182 * 300, len(schema.RAW_COLUMNS))
    assert 0.03 <= full["isFraud"].mean() <= 0.04
    days = full["TransactionDT"] // 86_400
    assert sorted(days.unique().tolist()) == list(range(182))
    assert days.max() == 181
    assert (days.value_counts() == 300).all()


def test_basic_validity(full: pd.DataFrame) -> None:
    assert set(full["isFraud"].unique()) == {0, 1}
    assert full["TransactionID"].is_unique
    assert full["TransactionID"].is_monotonic_increasing
    assert full["TransactionDT"].is_monotonic_increasing
    assert (full["TransactionDT"] >= 0).all()
    assert (full["TransactionAmt"] > 0).all()
    assert full["card1"].notna().all()


def test_cards_repeat(full: pd.DataFrame) -> None:
    per_card = full["card1"].value_counts()
    assert per_card.mean() > 10
    # Some cards have more than one transaction within 24 hours.
    ordered = full.sort_values(["card1", "TransactionDT"])
    gap = ordered.groupby("card1")["TransactionDT"].diff()
    assert (gap < 86_400).mean() > 0.1


def test_same_seed_gives_identical_output() -> None:
    first = generate(n_days=20, rows_per_day=100, seed=7)
    second = generate(n_days=20, rows_per_day=100, seed=7)
    assert _digest(first) == _digest(second)
    pd.testing.assert_frame_equal(first, second)


def test_default_seed_is_deterministic(full: pd.DataFrame) -> None:
    assert _digest(generate()) == _digest(full)


def test_different_seed_changes_output() -> None:
    first = generate(n_days=20, rows_per_day=100, seed=1)
    second = generate(n_days=20, rows_per_day=100, seed=2)
    assert _digest(first) != _digest(second)


def test_small_dataset_still_covers_every_day() -> None:
    small = generate(n_days=10, rows_per_day=50, seed=3)
    assert len(small) == 500
    assert sorted((small["TransactionDT"] // 86_400).unique().tolist()) == list(range(10))


def test_invalid_arguments_rejected() -> None:
    with pytest.raises(ValueError):
        generate(n_days=0)
    with pytest.raises(ValueError):
        generate(fraud_rate=0.9)


def test_fraud_signal_is_learnable_but_not_perfect(full: pd.DataFrame) -> None:
    """A model on raw columns beats the base rate clearly and is far from perfect."""
    data = full.copy()
    day = data["TransactionDT"] // 86_400
    for name in schema.CATEGORICAL_COLUMNS:
        data[name] = data[name].astype("category")
    features = schema.CATEGORICAL_COLUMNS + schema.NUMERIC_COLUMNS
    train, test = data[day < 120], data[day >= 150]
    model = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, random_state=0, verbose=-1)
    model.fit(train[features], train["isFraud"])
    pr_auc = average_precision_score(test["isFraud"], model.predict_proba(test[features])[:, 1])
    base_rate = test["isFraud"].mean()
    assert pr_auc > 5 * base_rate
    assert 0.3 <= pr_auc <= 0.7


def test_write_parquet_round_trip(tmp_path: Path) -> None:
    df = generate(n_days=5, rows_per_day=40, seed=9)
    path = write_parquet(df, tmp_path / "out" / "transactions.parquet")
    back = pd.read_parquet(path)
    assert list(back.columns) == schema.RAW_COLUMNS
    pd.testing.assert_frame_equal(back, df)


def test_cli_writes_file(tmp_path: Path) -> None:
    output = tmp_path / "t.parquet"
    exit_code = main(["--n-days", "4", "--rows-per-day", "30", "--output", str(output)])
    assert exit_code == 0
    assert len(pd.read_parquet(output)) == 120
