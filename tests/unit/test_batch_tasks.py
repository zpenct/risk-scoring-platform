"""Batch task functions: chain output, idempotency, and quality checks on bad data."""

from datetime import date
from pathlib import Path

import pandas as pd
import pytest
from tests.conftest import SmallWorld

from riskplat.batch import run as batch_run
from riskplat.batch import tasks
from riskplat.batch.tasks import BatchError, NoDataError, QualityError
from riskplat.config import Config
from riskplat.data.synthetic import OUTPUT_FILENAME, write_parquet
from riskplat.features import MODEL_FEATURES, compute_features
from riskplat.warehouse.base import PREDICTIONS_DAILY
from riskplat.warehouse.duckdb_wh import DuckDBWarehouse

# Small world: start_date 2017-12-01, test days 15-19.
DAY = date(2017, 12, 17)  # day_index 16
OTHER_DAY = date(2017, 12, 18)  # day_index 17


@pytest.fixture
def cfg(small_world: SmallWorld, tmp_path: Path) -> Config:
    """Own data, processed and warehouse folders per test; shares the trained models read-only."""
    paths = small_world.cfg.paths.model_copy(update={"models": str(small_world.models_dir)})
    config = small_world.cfg.model_copy(update={"root": tmp_path, "paths": paths})
    write_parquet(small_world.raw, config.synthetic_dir / OUTPUT_FILENAME)
    return config


def run_chain(cfg: Config, day: date = DAY) -> dict:
    return batch_run.run_date(day, cfg)


def warehouse_rows(cfg: Config, table: str, day: date) -> pd.DataFrame:
    wh = DuckDBWarehouse(cfg.warehouse_path)
    return wh.read_sql(
        f"SELECT * FROM {table} WHERE score_date = $d ORDER BY TransactionID", {"d": day}
    )


def test_chain_writes_files_and_partitions(cfg: Config, small_world: SmallWorld) -> None:
    summary = run_chain(cfg)
    expected_rows = int((small_world.raw["TransactionDT"] // 86400 == 16).sum())
    assert summary["rows"] == expected_rows
    assert tasks.features_path(cfg, DAY).is_file()
    assert tasks.predictions_path(cfg, DAY).is_file()
    assert tasks.features_path(cfg, DAY).parent.name == "date=2017-12-17"
    assert len(warehouse_rows(cfg, "features_daily", DAY)) == expected_rows
    assert len(warehouse_rows(cfg, "predictions_daily", DAY)) == expected_rows


def test_prediction_columns_and_deterministic_scored_at(cfg: Config) -> None:
    run_chain(cfg)
    preds = pd.read_parquet(tasks.predictions_path(cfg, DAY))
    assert list(preds.columns) == PREDICTIONS_DAILY.column_names
    assert (preds["scored_at"] == pd.Timestamp("2017-12-17 00:00:00")).all()
    assert preds["score"].between(0, 1).all()
    assert set(preds["decision"]) <= {"allow", "block"}
    assert (preds["model_version"] == "v1").all()


def test_feature_file_has_key_and_model_columns_but_no_label(cfg: Config) -> None:
    tasks.build_features(DAY, cfg)
    features = pd.read_parquet(tasks.features_path(cfg, DAY))
    assert list(features.columns) == ["score_date", "TransactionID", "card_uid", *MODEL_FEATURES]
    assert "isFraud" not in features.columns


def test_day_features_equal_full_history_features(cfg: Config, small_world: SmallWorld) -> None:
    """Counts and ratios at the start of a day must see the earlier days."""
    tasks.build_features(DAY, cfg)
    got = pd.read_parquet(tasks.features_path(cfg, DAY)).set_index("TransactionID")
    raw = small_world.raw
    full = compute_features(raw).set_index(raw["TransactionID"])
    full = full.loc[got.index, ["card_uid", *MODEL_FEATURES]]
    pd.testing.assert_frame_equal(got[full.columns], full, check_dtype=False)
    assert (got["txn_count_24h"] > 0).any()  # the check is only meaningful if history mattered


def test_rerun_gives_identical_files_and_partitions(cfg: Config) -> None:
    run_chain(cfg)
    files = [tasks.features_path(cfg, DAY), tasks.predictions_path(cfg, DAY)]
    frames_1 = [pd.read_parquet(f) for f in files]
    bytes_1 = [f.read_bytes() for f in files]
    wh_1 = [warehouse_rows(cfg, t, DAY) for t in ("features_daily", "predictions_daily")]

    run_chain(cfg)
    frames_2 = [pd.read_parquet(f) for f in files]
    wh_2 = [warehouse_rows(cfg, t, DAY) for t in ("features_daily", "predictions_daily")]

    for first, second in zip(frames_1, frames_2, strict=True):
        pd.testing.assert_frame_equal(first, second)
    for first, second in zip(wh_1, wh_2, strict=True):
        assert len(first) == len(second) > 0
        pd.testing.assert_frame_equal(first, second)
    assert bytes_1 == [f.read_bytes() for f in files]


def test_other_dates_are_not_touched(cfg: Config) -> None:
    run_chain(cfg, OTHER_DAY)
    before = warehouse_rows(cfg, "predictions_daily", OTHER_DAY)
    run_chain(cfg, DAY)
    run_chain(cfg, DAY)
    pd.testing.assert_frame_equal(before, warehouse_rows(cfg, "predictions_daily", OTHER_DAY))


def test_publish_returns_counts(cfg: Config) -> None:
    tasks.build_features(DAY, cfg)
    tasks.batch_predict(DAY, cfg)
    counts = tasks.publish_to_warehouse(DAY, cfg)
    assert counts["features_daily"] == counts["predictions_daily"] > 0


def test_string_dates_are_accepted(cfg: Config) -> None:
    path = tasks.build_features("2017-12-17", cfg)
    assert path == tasks.features_path(cfg, DAY)
    with pytest.raises(BatchError, match="YYYY-MM-DD"):
        tasks.as_date("17/12/2017")


# Dates without transactions


@pytest.mark.parametrize("bad_day", [date(2017, 11, 30), date(2017, 12, 21), date(2020, 1, 1)])
def test_date_without_transactions_raises_clear_error(cfg: Config, bad_day: date) -> None:
    with pytest.raises(NoDataError, match=f"No transactions for {bad_day}"):
        tasks.build_features(bad_day, cfg)
    with pytest.raises(NoDataError, match="covers 2017-12-01 to 2017-12-20"):
        tasks.quality_check(bad_day, cfg)
    assert not tasks.partition_dir(cfg, bad_day).exists()


# Missing inputs


def test_predict_without_features_names_the_missing_step(cfg: Config) -> None:
    with pytest.raises(BatchError, match="build_features"):
        tasks.batch_predict(DAY, cfg)


def test_predict_refuses_model_from_other_data_source(cfg: Config) -> None:
    tasks.build_features(DAY, cfg)
    real = cfg.model_copy(update={"data_source": "real"})
    with pytest.raises(BatchError, match="trained on 'synthetic'"):
        tasks.batch_predict(DAY, real)


# Quality check on injected bad data


def tamper_predictions(cfg: Config, edit) -> None:
    """Change predictions.parquet and republish, as if a task had produced bad output."""
    path = tasks.predictions_path(cfg, DAY)
    preds = pd.read_parquet(path)
    edit(preds)
    preds.to_parquet(path, index=False)
    DuckDBWarehouse(cfg.warehouse_path).write_partition("predictions_daily", DAY, preds)


def test_quality_passes_on_good_run(cfg: Config) -> None:
    run_chain(cfg)
    assert tasks.quality_check(DAY, cfg)["rows"] > 0


def test_quality_fails_on_null_score(cfg: Config) -> None:
    run_chain(cfg)
    tamper_predictions(cfg, lambda p: p.__setitem__("score", p["score"].mask(p.index == 0)))
    with pytest.raises(QualityError, match="1 null scores"):
        tasks.quality_check(DAY, cfg)


def test_quality_fails_on_score_out_of_range(cfg: Config) -> None:
    run_chain(cfg)
    tamper_predictions(cfg, lambda p: p.__setitem__("score", p["score"].mask(p.index == 0, 1.5)))
    with pytest.raises(QualityError, match="outside"):
        tasks.quality_check(DAY, cfg)


def test_quality_fails_on_missing_rows(cfg: Config) -> None:
    run_chain(cfg)
    path = tasks.predictions_path(cfg, DAY)
    preds = pd.read_parquet(path)
    DuckDBWarehouse(cfg.warehouse_path).write_partition("predictions_daily", DAY, preds.iloc[:-5])
    with pytest.raises(QualityError, match="no prediction"):
        tasks.quality_check(DAY, cfg)


def test_quality_fails_when_partition_was_never_published(cfg: Config) -> None:
    tasks.build_features(DAY, cfg)
    tasks.batch_predict(DAY, cfg)
    with pytest.raises(QualityError, match="no partition"):
        tasks.quality_check(DAY, cfg, warehouse=DuckDBWarehouse(cfg.warehouse_path))


def test_quality_fails_when_decision_contradicts_threshold(cfg: Config) -> None:
    run_chain(cfg)

    def flip(preds: pd.DataFrame) -> None:
        preds["decision"] = preds["decision"].map({"allow": "block", "block": "allow"})

    tamper_predictions(cfg, flip)
    with pytest.raises(QualityError, match="do not match the threshold"):
        tasks.quality_check(DAY, cfg)


def test_quality_fails_on_duplicate_rows(cfg: Config) -> None:
    run_chain(cfg)
    tamper_predictions(
        cfg,
        lambda p: p.__setitem__(
            "TransactionID", p["TransactionID"].mask(p.index == 1, p["TransactionID"].iloc[0])
        ),
    )
    with pytest.raises(QualityError, match="duplicate"):
        tasks.quality_check(DAY, cfg)


def test_quality_reports_all_problems_at_once(cfg: Config) -> None:
    run_chain(cfg)

    def damage(preds: pd.DataFrame) -> None:
        preds["score"] = preds["score"].mask(preds.index == 0)
        preds["score"] = preds["score"].mask(preds.index == 1, 2.0)

    tamper_predictions(cfg, damage)
    with pytest.raises(QualityError) as info:
        tasks.quality_check(DAY, cfg)
    message = str(info.value)
    assert "null scores" in message and "outside [0, 1]" in message


def test_cli_returns_error_code_for_missing_date(
    cfg: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(batch_run, "load_config", lambda: cfg)
    assert batch_run.main(["--date", "2017-12-17"]) == 0
    assert batch_run.main(["--date", "2030-01-01"]) == 1
