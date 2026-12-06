"""Simulated drift is detected on the affected days, and clean days stay clean.

Small world: 20 days of synthetic data, test days 15-19 (2017-12-16 .. 2017-12-20). With
``simulate_last_days = 2`` the last two test days (18 and 19) carry simulated drift.
"""

import json
from datetime import date

import pandas as pd
import pytest

from riskplat.batch import tasks
from riskplat.batch.backfill import date_range, run_backfill
from riskplat.config import Config
from riskplat.drift import monitor, simulate
from riskplat.warehouse.duckdb_wh import DuckDBWarehouse

TEST_DAYS = date_range(date(2017, 12, 16), date(2017, 12, 20))
CLEAN_DAYS = TEST_DAYS[:3]
DRIFTED_DAYS = TEST_DAYS[3:]
SIMULATED_DAYS = 2


def run_everything(cfg: Config) -> pd.DataFrame:
    """Batch scoring and drift monitoring over the whole test period; return ``drift_daily``."""
    batch = run_backfill(TEST_DAYS, cfg, retry_delay_seconds=0)
    assert batch.ok, batch.failed
    assert monitor.run_all(cfg) == {}
    return monitor.read_drift(DuckDBWarehouse(cfg.warehouse_path))


@pytest.fixture
def with_injection(batch_cfg: Config) -> Config:
    drift = batch_cfg.drift.model_copy(
        update={"simulate": True, "simulate_last_days": SIMULATED_DAYS}
    )
    return batch_cfg.model_copy(update={"drift": drift})


@pytest.fixture
def without_injection(batch_cfg: Config) -> Config:
    assert batch_cfg.drift.simulate is False
    return batch_cfg


def statuses(drift: pd.DataFrame, days: list[date], feature: str) -> list[str]:
    rows = drift[drift["feature"] == feature].set_index("score_date")
    return [rows.loc[day, "status"] for day in days]


def test_injection_on_affected_days_are_critical_for_amount_and_score(
    with_injection: Config,
) -> None:
    drift = run_everything(with_injection)
    assert statuses(drift, DRIFTED_DAYS, "transaction_amt") == ["critical"] * 2
    assert statuses(drift, DRIFTED_DAYS, "score") == ["critical"] * 2


def test_injection_on_clean_days_have_no_critical_status(with_injection: Config) -> None:
    drift = run_everything(with_injection)
    clean = drift[drift["score_date"].isin(CLEAN_DAYS)]
    assert len(clean) == 8 * len(CLEAN_DAYS)
    assert "critical" not in set(clean["status"])


def test_injection_on_the_product_mix_shift_is_detected(with_injection: Config) -> None:
    drift = run_everything(with_injection)
    assert statuses(drift, DRIFTED_DAYS, "product_cd") == ["critical"] * 2


def test_every_row_of_a_drifted_day_is_labelled_simulated(with_injection: Config) -> None:
    drift = run_everything(with_injection)
    flags = drift.groupby("score_date")["simulated"].all()
    assert flags.loc[DRIFTED_DAYS].all()
    assert not drift[drift["score_date"].isin(CLEAN_DAYS)]["simulated"].any()
    # all rows of a day agree, so no day is partly labelled
    assert (drift.groupby("score_date")["simulated"].nunique() == 1).all()


def test_report_carries_the_simulated_label(with_injection: Config) -> None:
    run_everything(with_injection)
    text = monitor.write_report(with_injection).read_text(encoding="utf-8")
    assert "SIMULATED DRIFT" in text
    for day in DRIFTED_DAYS:
        assert f"| {day} | SIMULATED | critical |" in text
    for day in CLEAN_DAYS:
        assert f"| {day} | no |" in text


def test_injection_off_has_no_critical_status_on_any_day(without_injection: Config) -> None:
    drift = run_everything(without_injection)
    assert set(drift["score_date"]) == set(TEST_DAYS)
    assert "critical" not in set(drift["status"])
    assert not drift["simulated"].any()
    text = monitor.write_report(without_injection).read_text(encoding="utf-8")
    assert "SIMULATED" not in text


def test_rerunning_without_injection_clears_the_simulated_label(
    with_injection: Config, without_injection: Config
) -> None:
    run_everything(with_injection)
    assert tasks.read_simulated(with_injection, DRIFTED_DAYS[0]) is True
    run_everything(without_injection)
    assert tasks.read_simulated(without_injection, DRIFTED_DAYS[0]) is False
    drift = monitor.read_drift(DuckDBWarehouse(without_injection.warehouse_path))
    assert not drift["simulated"].any()
    assert "critical" not in set(drift["status"])


def test_marker_file_says_the_drift_is_simulated(with_injection: Config) -> None:
    run_everything(with_injection)
    marker = json.loads(tasks.simulation_path(with_injection, DRIFTED_DAYS[0]).read_text("utf-8"))
    assert marker["simulated"] is True
    assert marker["simulated_rows"] > 0
    assert "simulated" in marker["note"]
    clean = json.loads(tasks.simulation_path(with_injection, CLEAN_DAYS[0]).read_text("utf-8"))
    assert clean["simulated"] is False


def test_injected_batch_run_twice_gives_the_same_drift_rows(with_injection: Config) -> None:
    first = run_everything(with_injection)
    second = run_everything(with_injection)
    pd.testing.assert_frame_equal(first, second)
    assert len(second) == 8 * len(TEST_DAYS)


def test_injection_changes_only_the_last_days_and_never_the_labels(
    with_injection: Config, small_world
) -> None:
    changed = tasks.load_raw(with_injection, small_world.raw)
    raw = small_world.raw
    day = raw["TransactionDT"] // 86_400
    last_days = day >= 19 - SIMULATED_DAYS + 1
    assert changed.loc[~last_days, raw.columns].equals(raw.loc[~last_days])
    assert changed["isFraud"].equals(raw["isFraud"])
    assert changed["simulated"].equals(last_days)
    ratio = changed.loc[last_days, "TransactionAmt"] / raw.loc[last_days, "TransactionAmt"]
    assert ratio.round(9).eq(with_injection.drift.simulate_amount_factor).all()
    assert (changed.loc[last_days, "ProductCD"] != raw.loc[last_days, "ProductCD"]).any()
    assert simulate.SIMULATED_COLUMN not in raw.columns  # the input table is not modified
