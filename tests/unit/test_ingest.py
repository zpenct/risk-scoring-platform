from pathlib import Path

import pandas as pd
import pytest

from riskplat.config import Config, load_config
from riskplat.data import schema
from riskplat.data.ingest import (
    IDENTITY_FILE,
    TRANSACTION_FILE,
    DataError,
    check_day_range,
    load_transactions,
    main,
    summarize,
    validate_transactions,
)
from riskplat.data.synthetic import generate

DAY = 86_400


def _cfg(tmp_path: Path, source: str) -> Config:
    return load_config(env={}).model_copy(update={"root": tmp_path, "data_source": source})


@pytest.fixture(scope="module")
def small() -> pd.DataFrame:
    return generate(n_days=6, rows_per_day=50, seed=5)


def _write_real_fixture(raw_dir: Path, df: pd.DataFrame, day_offset: int = 1) -> None:
    """Write a CSV pair in the IEEE-CIS layout (extra columns, hyphenated identity names)."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    transactions = df.drop(columns=["DeviceType"]).copy()
    transactions["TransactionDT"] = transactions["TransactionDT"] + day_offset * DAY
    transactions["dist1"] = 1.5  # a column the platform does not use
    transactions.to_csv(raw_dir / TRANSACTION_FILE, index=False)
    has_device = df["DeviceType"].notna()
    identity = pd.DataFrame(
        {
            "TransactionID": df.loc[has_device, "TransactionID"],
            "id-01": -5.0,
            "DeviceType": df.loc[has_device, "DeviceType"],
            "DeviceInfo": "Windows",
        }
    )
    identity.to_csv(raw_dir / IDENTITY_FILE, index=False)


def test_real_data_is_merged_selected_and_shifted(tmp_path: Path, small: pd.DataFrame) -> None:
    cfg = _cfg(tmp_path, "real")
    _write_real_fixture(cfg.raw_dir, small, day_offset=1)

    loaded = load_transactions(cfg)

    assert list(loaded.columns) == schema.RAW_COLUMNS
    assert len(loaded) == len(small)
    assert loaded.attrs["day_offset_seconds"] == DAY
    assert (loaded["TransactionDT"] // DAY).min() == 0
    pd.testing.assert_frame_equal(loaded, small, check_exact=False)


def test_real_data_without_identity_row_has_missing_device(
    tmp_path: Path, small: pd.DataFrame
) -> None:
    cfg = _cfg(tmp_path, "real")
    _write_real_fixture(cfg.raw_dir, small)
    loaded = load_transactions(cfg)
    assert loaded["DeviceType"].isna().sum() == small["DeviceType"].isna().sum()


def test_missing_real_file_is_actionable(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, "real")
    with pytest.raises(DataError) as info:
        load_transactions(cfg)
    message = str(info.value)
    assert TRANSACTION_FILE in message
    assert "SETUP.md" in message
    assert "Real data" in message


def test_missing_identity_file_is_actionable(tmp_path: Path, small: pd.DataFrame) -> None:
    cfg = _cfg(tmp_path, "real")
    _write_real_fixture(cfg.raw_dir, small)
    (cfg.raw_dir / IDENTITY_FILE).unlink()
    with pytest.raises(DataError, match=IDENTITY_FILE):
        load_transactions(cfg)


def test_missing_column_in_real_file_is_named(tmp_path: Path, small: pd.DataFrame) -> None:
    cfg = _cfg(tmp_path, "real")
    _write_real_fixture(cfg.raw_dir, small)
    path = cfg.raw_dir / TRANSACTION_FILE
    pd.read_csv(path).drop(columns=["card4", "C13"]).to_csv(path, index=False)
    with pytest.raises(DataError) as info:
        load_transactions(cfg)
    assert "card4" in str(info.value)
    assert "C13" in str(info.value)


def test_synthetic_is_generated_when_missing(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, "synthetic")
    assert not (cfg.synthetic_dir / "transactions.parquet").exists()
    df = load_transactions(cfg)
    assert (cfg.synthetic_dir / "transactions.parquet").is_file()
    assert df.shape == (182 * 300, len(schema.RAW_COLUMNS))
    assert df.attrs["day_offset_seconds"] == 0
    # Second load reads the file and returns the same data.
    pd.testing.assert_frame_equal(load_transactions(cfg), df)


def test_validate_rejects_bad_content(small: pd.DataFrame) -> None:
    with pytest.raises(DataError, match="Missing required columns"):
        validate_transactions(small.drop(columns=["card1"]))
    with pytest.raises(DataError, match="no rows"):
        validate_transactions(small.iloc[0:0])

    negative = small.copy()
    negative.loc[negative.index[0], "TransactionDT"] = -1
    with pytest.raises(DataError, match="non-negative"):
        validate_transactions(negative)

    bad_label = small.copy()
    bad_label.loc[bad_label.index[0], "isFraud"] = 2
    with pytest.raises(DataError, match="must be 0 or 1"):
        validate_transactions(bad_label)

    bad_type = small.copy().astype({"TransactionAmt": "object"})
    bad_type.loc[bad_type.index[0], "TransactionAmt"] = "abc"
    with pytest.raises(DataError, match="TransactionAmt"):
        validate_transactions(bad_type)


def test_summary_and_day_range_check(small: pd.DataFrame) -> None:
    cfg = load_config(env={})
    summary = summarize(small, cfg)
    assert summary["rows"] == 300
    assert (summary["day_min"], summary["day_max"]) == (0, 5)
    assert summary["source"] == "synthetic"

    with pytest.raises(DataError, match="0-5"):
        check_day_range(small, cfg)
    check_day_range(generate(), cfg)


def test_day_range_check_fails_when_real_data_is_not_shifted_to_0_181(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, "real")
    df = generate(n_days=182, rows_per_day=5, seed=1)
    _write_real_fixture(cfg.raw_dir, df, day_offset=1)
    loaded = load_transactions(cfg)
    check_day_range(loaded, cfg)  # days 1-182 in the file become 0-181

    short = loaded[loaded["TransactionDT"] // DAY < 181]
    with pytest.raises(DataError, match="D24"):
        check_day_range(short, cfg)


def test_cli_reports_missing_data_without_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    cfg = _cfg(tmp_path, "real")
    monkeypatch.setattr("riskplat.data.ingest.load_config", lambda: cfg)
    assert main([]) == 1
    assert "SETUP.md" in caplog.text
