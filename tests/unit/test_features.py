import numpy as np
import pandas as pd
import pytest

from riskplat.data import schema
from riskplat.data.synthetic import generate
from riskplat.features import (
    DERIVED_FEATURES,
    MODEL_FEATURES,
    RAW_FEATURES,
    V1_FEATURES,
    compute_features,
    make_card_uid,
)
from riskplat.features.build import MEAN_WINDOW_SECONDS

DAY = 86_400
HOUR = 3_600


@pytest.fixture(scope="module")
def data() -> pd.DataFrame:
    return generate(n_days=30, rows_per_day=100, seed=3)


def _events(rows: list[tuple[int, int, float]]) -> pd.DataFrame:
    """Rows ``(card1, TransactionDT, TransactionAmt)`` on top of one template transaction."""
    template = generate(n_days=2, rows_per_day=5, seed=0).iloc[0]
    frame = pd.DataFrame([template] * len(rows)).reset_index(drop=True)
    frame["card1"] = [r[0] for r in rows]
    frame["TransactionDT"] = [r[1] for r in rows]
    frame["TransactionAmt"] = [r[2] for r in rows]
    return frame


# Feature lists


def test_feature_lists() -> None:
    meta = {schema.ID_COLUMN, schema.LABEL_COLUMN, schema.TIME_COLUMN, "card_uid"}
    assert not meta & set(MODEL_FEATURES)
    assert len(MODEL_FEATURES) == len(set(MODEL_FEATURES))
    assert MODEL_FEATURES == RAW_FEATURES + DERIVED_FEATURES
    assert set(V1_FEATURES) < set(MODEL_FEATURES)
    assert not {"txn_count_24h", "amt_ratio_to_card_mean"} & set(V1_FEATURES)
    assert 30 <= len(RAW_FEATURES) <= 35


def test_output_columns_and_index(data: pd.DataFrame) -> None:
    sample = data.iloc[::7]
    out = compute_features(sample)
    assert list(out.columns) == ["card_uid", *MODEL_FEATURES]
    assert out.index.equals(sample.index)


def test_missing_columns_rejected(data: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="card4"):
        compute_features(data.drop(columns=["card4"]))


# card_uid


def test_card_uid_format() -> None:
    df = pd.DataFrame(
        {
            "card1": [13926, 13926, 1000],
            "card2": [361.0, np.nan, 100.5],
            "card4": ["visa", "visa", None],
            "addr1": [315.0, 315.0, np.nan],
        }
    )
    assert make_card_uid(df).tolist() == ["13926_361_visa_315", "13926__visa_315", "1000_100.5__"]


# Hand-computed values


def test_first_transaction_of_a_card() -> None:
    out = compute_features(_events([(1, 5000, 40.0)]))
    assert out["txn_count_24h"].iloc[0] == 0
    assert out["amt_ratio_to_card_mean"].iloc[0] == 1.0


def test_count_and_ratio_hand_computed() -> None:
    out = compute_features(
        _events(
            [
                (1, 0, 10.0),
                (1, HOUR, 30.0),
                (2, HOUR, 99.0),  # other card, never counted for card 1
                (1, HOUR + DAY, 50.0),  # event at HOUR is exactly 24h earlier: counted
                (1, HOUR + DAY + 1, 60.0),  # event at HOUR is now 24h + 1s old: not counted
            ]
        )
    )
    assert out["txn_count_24h"].tolist() == [0, 1, 0, 1, 1]
    # mean of earlier amounts: none, 10, none, (10+30)/2, (10+30+50)/3
    assert out["amt_ratio_to_card_mean"].tolist() == pytest.approx(
        [1.0, 30 / 10, 1.0, 50 / 20, 60 / 30]
    )


def test_events_at_the_same_time_do_not_see_each_other() -> None:
    out = compute_features(_events([(1, 1000, 10.0), (1, 1000, 500.0)]))
    assert out["txn_count_24h"].tolist() == [0, 0]
    assert out["amt_ratio_to_card_mean"].tolist() == [1.0, 1.0]


def test_mean_ignores_events_older_than_the_mean_window() -> None:
    out = compute_features(_events([(1, 0, 1000.0), (1, MEAN_WINDOW_SECONDS + 1, 10.0)]))
    assert out["txn_count_24h"].tolist() == [0, 0]
    assert out["amt_ratio_to_card_mean"].iloc[1] == 1.0


def test_hour_of_day() -> None:
    out = compute_features(_events([(1, 0, 1.0), (1, 25 * HOUR + 5, 1.0), (1, 47 * HOUR, 1.0)]))
    assert out["hour_of_day"].tolist() == [0, 1, 23]


# Leakage


def test_future_rows_do_not_change_features(data: pd.DataFrame) -> None:
    full = compute_features(data)
    rng = np.random.default_rng(0)
    for position in rng.choice(len(data), size=15, replace=False):
        t = data["TransactionDT"].iloc[position]
        up_to_t = data[data["TransactionDT"] <= t]
        partial = compute_features(up_to_t)
        label = data.index[position]
        pd.testing.assert_series_equal(
            partial.loc[label], full.loc[label], check_exact=True, check_names=False
        )


def test_row_order_does_not_change_features(data: pd.DataFrame) -> None:
    shuffled = data.sample(frac=1.0, random_state=1)
    pd.testing.assert_frame_equal(
        compute_features(shuffled).sort_index(), compute_features(data), check_exact=True
    )


def test_own_amount_and_time_never_enter_own_history(data: pd.DataFrame) -> None:
    window = data.iloc[:3000]
    # Pick a row with earlier history on its card.
    base = compute_features(window)
    position = int(np.flatnonzero((base["txn_count_24h"] > 0).to_numpy())[-1])
    label = window.index[position]

    changed = window.copy()
    changed.loc[label, "TransactionAmt"] = changed.loc[label, "TransactionAmt"] * 7.0
    after = compute_features(changed)

    assert after.loc[label, "txn_count_24h"] == base.loc[label, "txn_count_24h"]
    # The ratio denominator (mean of earlier amounts) is unchanged, so the ratio scales exactly.
    assert after.loc[label, "amt_ratio_to_card_mean"] == pytest.approx(
        base.loc[label, "amt_ratio_to_card_mean"] * 7.0
    )


# Batch / online parity


def _history_for(data: pd.DataFrame, uids: pd.Series, row: int, *, earlier_only: bool) -> dict:
    uid = uids.iloc[row]
    t = data["TransactionDT"].iloc[row]
    same_card = (uids == uid).to_numpy()
    if earlier_only:
        same_card = same_card & (data["TransactionDT"] < t).to_numpy()
    events = data.loc[same_card, ["TransactionDT", "TransactionAmt"]]
    return {uid: list(zip(events["TransactionDT"], events["TransactionAmt"], strict=True))}


@pytest.mark.parametrize("earlier_only", [True, False])
def test_online_mode_equals_batch_mode_for_200_transactions(
    data: pd.DataFrame, earlier_only: bool
) -> None:
    batch = compute_features(data)
    uids = batch["card_uid"]
    positions = np.random.default_rng(42).choice(len(data), size=200, replace=False)

    online_rows = []
    for position in positions:
        history = _history_for(data, uids, int(position), earlier_only=earlier_only)
        online_rows.append(compute_features(data.iloc[[position]], history=history))

    online = pd.concat(online_rows)
    pd.testing.assert_frame_equal(online, batch.iloc[positions], check_exact=True)


def test_online_mode_without_history_gives_defaults(data: pd.DataFrame) -> None:
    out = compute_features(data.iloc[:5], history={})
    assert (out["txn_count_24h"] == 0).all()
    assert (out["amt_ratio_to_card_mean"] == 1.0).all()


# Signal sanity


def test_burst_cards_have_higher_counts_on_fraud_rows(data: pd.DataFrame) -> None:
    out = compute_features(data)
    fraud = data["isFraud"] == 1
    assert out.loc[fraud, "txn_count_24h"].mean() > out.loc[~fraud, "txn_count_24h"].mean()
    assert (
        out.loc[fraud, "amt_ratio_to_card_mean"].median()
        > out.loc[~fraud, "amt_ratio_to_card_mean"].median()
    )


def _reference_card_uid(df: pd.DataFrame) -> pd.Series:
    """The original (slower) card_uid, kept to prove the fast one gives the same text."""
    from riskplat.features.build import CARD_UID_COLUMNS, _format_part

    parts = [df[column].map(_format_part) for column in CARD_UID_COLUMNS]
    uid = parts[0]
    for part in parts[1:]:
        uid = uid + "_" + part
    return uid


def test_card_uid_matches_the_reference_implementation(data: pd.DataFrame) -> None:
    frame = data.copy()
    frame.loc[frame.index[::9], "card2"] = np.nan  # missing parts
    frame.loc[frame.index[::13], "card4"] = np.nan
    frame.loc[frame.index[::17], "addr1"] = 315.5  # a number that is not whole
    got, expected = make_card_uid(frame), _reference_card_uid(frame)
    pd.testing.assert_series_equal(got, expected)
    pd.testing.assert_series_equal(
        make_card_uid(frame.iloc[[4]]), _reference_card_uid(frame.iloc[[4]])
    )
    shuffled = frame.sample(frac=1.0, random_state=0)  # the index is kept
    pd.testing.assert_series_equal(make_card_uid(shuffled), _reference_card_uid(shuffled))
