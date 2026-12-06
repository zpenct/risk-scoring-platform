import pandas as pd
import pytest

from riskplat.config import load_config
from riskplat.data.synthetic import generate
from riskplat.drift import simulate


@pytest.fixture(scope="module")
def raw() -> pd.DataFrame:
    return generate(n_days=20, rows_per_day=100, seed=3)


def days(frame: pd.DataFrame) -> pd.Series:
    return frame["TransactionDT"] // 86_400


def test_marks_and_scales_only_the_last_days(raw: pd.DataFrame) -> None:
    out = simulate.inject(raw, last_n_days=3, amt_factor=2.0)
    window = days(raw) >= 17
    assert out["simulated"].equals(window)
    untouched = out.loc[~window, raw.columns]
    pd.testing.assert_frame_equal(untouched, raw.loc[~window])
    scaled = out.loc[window, "TransactionAmt"] / raw.loc[window, "TransactionAmt"]
    assert scaled.round(9).eq(2.0).all()


def test_does_not_modify_the_input(raw: pd.DataFrame) -> None:
    before = raw.copy()
    simulate.inject(raw)
    pd.testing.assert_frame_equal(raw, before)
    assert "simulated" not in raw.columns


def test_product_mix_moves_towards_the_rarest_product(raw: pd.DataFrame) -> None:
    out = simulate.inject(raw, last_n_days=5, amt_factor=1.0)
    window = out["simulated"]
    rarest = raw.loc[~window, "ProductCD"].value_counts().sort_index().idxmin()
    before = (raw.loc[window, "ProductCD"] == rarest).mean()
    after = (out.loc[window, "ProductCD"] == rarest).mean()
    assert after > before + 0.3
    assert set(out["ProductCD"].dropna()) <= set(raw["ProductCD"].dropna())
    assert out["ProductCD"].equals(
        out["ProductCD"].where(window | (out["ProductCD"] == raw["ProductCD"]))
    )


def test_product_shift_can_be_switched_off(raw: pd.DataFrame) -> None:
    out = simulate.inject(raw, last_n_days=5, product_shift=False)
    assert out["ProductCD"].equals(raw["ProductCD"])


def test_result_is_deterministic(raw: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(simulate.inject(raw), simulate.inject(raw))


def test_injecting_twice_does_not_compound(raw: pd.DataFrame) -> None:
    once = simulate.inject(raw, amt_factor=3.0)
    twice = simulate.inject(once, amt_factor=3.0)
    assert twice is once


def test_end_day_moves_the_window(raw: pd.DataFrame) -> None:
    out = simulate.inject(raw, last_n_days=2, end_day=10)
    assert out["simulated"].equals((days(raw) >= 9) & (days(raw) <= 10))


def test_labels_and_ids_are_never_changed(raw: pd.DataFrame) -> None:
    out = simulate.inject(raw)
    assert out["isFraud"].equals(raw["isFraud"])
    assert out["TransactionID"].equals(raw["TransactionID"])


def test_invalid_arguments_are_rejected(raw: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="last_n_days"):
        simulate.inject(raw, last_n_days=0)
    with pytest.raises(ValueError, match="amt_factor"):
        simulate.inject(raw, amt_factor=0)


def test_config_switch_controls_injection(raw: pd.DataFrame) -> None:
    cfg = load_config(env={})
    assert cfg.drift.simulate is False
    assert simulate.inject_from_config(raw, cfg) is raw
    on = cfg.model_copy(update={"drift": cfg.drift.model_copy(update={"simulate": True})})
    out = simulate.inject_from_config(raw, on)
    assert "simulated" in out.columns
    # window ends at the last test day (181), not at the last day present in the data
    assert not out["simulated"].any()


def test_environment_variable_turns_simulation_on() -> None:
    assert load_config(env={"SIMULATE_DRIFT": "true"}).drift.simulate is True
