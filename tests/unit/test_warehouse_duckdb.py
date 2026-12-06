"""DuckDB warehouse: idempotent partition writes, isolation between dates, rollback on failure."""

from datetime import UTC, date, datetime
from pathlib import Path

import pandas as pd
import pytest

from riskplat.warehouse import Warehouse, WarehouseError, get_warehouse
from riskplat.warehouse.duckdb_wh import DuckDBWarehouse

DAY_A = date(2018, 4, 30)
DAY_B = date(2018, 5, 1)


def predictions(day: date, n: int = 5, base_id: int = 100) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "score_date": [day] * n,
            "TransactionID": [base_id + i for i in range(n)],
            "score": [0.1 * i for i in range(n)],
            "decision": ["allow"] * n,
            "model_version": ["v1"] * n,
            "threshold": [0.5] * n,
            "scored_at": [datetime(day.year, day.month, day.day, tzinfo=UTC).replace(tzinfo=None)]
            * n,
        }
    )


def stored(wh: DuckDBWarehouse, day: date) -> pd.DataFrame:
    return wh.read_sql(
        "SELECT * FROM predictions_daily WHERE score_date = $d ORDER BY TransactionID",
        {"d": day},
    )


@pytest.fixture
def wh(tmp_path: Path) -> DuckDBWarehouse:
    return DuckDBWarehouse(tmp_path / "wh.duckdb")


def test_implements_protocol(wh: DuckDBWarehouse) -> None:
    assert isinstance(wh, Warehouse)


def test_write_returns_row_count_and_reads_back(wh: DuckDBWarehouse) -> None:
    assert wh.write_partition("predictions_daily", DAY_A, predictions(DAY_A, 5)) == 5
    out = stored(wh, DAY_A)
    assert len(out) == 5
    assert out["TransactionID"].tolist() == [100, 101, 102, 103, 104]


def test_same_date_twice_keeps_one_copy(wh: DuckDBWarehouse) -> None:
    df = predictions(DAY_A, 5)
    wh.write_partition("predictions_daily", DAY_A, df)
    first = stored(wh, DAY_A)
    wh.write_partition("predictions_daily", DAY_A, df)
    second = stored(wh, DAY_A)
    assert len(second) == 5
    pd.testing.assert_frame_equal(first, second)


def test_rewrite_replaces_content(wh: DuckDBWarehouse) -> None:
    wh.write_partition("predictions_daily", DAY_A, predictions(DAY_A, 5))
    wh.write_partition("predictions_daily", DAY_A, predictions(DAY_A, 2, base_id=900))
    assert stored(wh, DAY_A)["TransactionID"].tolist() == [900, 901]


def test_writing_one_date_leaves_other_dates_alone(wh: DuckDBWarehouse) -> None:
    wh.write_partition("predictions_daily", DAY_A, predictions(DAY_A, 5))
    wh.write_partition("predictions_daily", DAY_B, predictions(DAY_B, 3, base_id=500))
    before = stored(wh, DAY_A)
    wh.write_partition("predictions_daily", DAY_B, predictions(DAY_B, 7, base_id=500))
    pd.testing.assert_frame_equal(before, stored(wh, DAY_A))
    assert len(stored(wh, DAY_B)) == 7


def test_failure_mid_write_keeps_previous_partition(wh: DuckDBWarehouse) -> None:
    """The DELETE has already run when the INSERT fails; the rollback must restore the rows."""
    wh.write_partition("predictions_daily", DAY_A, predictions(DAY_A, 5))
    before = stored(wh, DAY_A)
    bad = predictions(DAY_A, 3).astype({"score": "object"})
    bad.loc[2, "score"] = "not a number"  # cannot be cast to DOUBLE: fails inside the INSERT
    with pytest.raises(Exception, match="not a number"):
        wh.write_partition("predictions_daily", DAY_A, bad)
    pd.testing.assert_frame_equal(before, stored(wh, DAY_A))


def test_failure_does_not_block_next_write(wh: DuckDBWarehouse) -> None:
    bad = predictions(DAY_A, 2).astype({"score": "object"})
    bad.loc[0, "score"] = "x"
    with pytest.raises(Exception, match="x"):
        wh.write_partition("predictions_daily", DAY_A, bad)
    assert wh.write_partition("predictions_daily", DAY_A, predictions(DAY_A, 2)) == 2


def test_partition_exists(wh: DuckDBWarehouse) -> None:
    assert not wh.partition_exists("predictions_daily", DAY_A)  # table does not exist yet
    wh.write_partition("predictions_daily", DAY_A, predictions(DAY_A))
    assert wh.partition_exists("predictions_daily", DAY_A)
    assert not wh.partition_exists("predictions_daily", DAY_B)


def test_read_sql_uses_parameters(wh: DuckDBWarehouse) -> None:
    wh.write_partition("predictions_daily", DAY_A, predictions(DAY_A, 5))
    out = wh.read_sql(
        "SELECT count(*) AS n FROM predictions_daily WHERE TransactionID >= $min_id",
        {"min_id": 102},
    )
    assert out["n"].iloc[0] == 3


def test_rejects_rows_for_another_date(wh: DuckDBWarehouse) -> None:
    with pytest.raises(WarehouseError, match="score_date"):
        wh.write_partition("predictions_daily", DAY_B, predictions(DAY_A))
    assert not wh.partition_exists("predictions_daily", DAY_B)


def test_rejects_unknown_table_and_missing_columns(wh: DuckDBWarehouse) -> None:
    with pytest.raises(WarehouseError, match="Unknown table"):
        wh.write_partition("nope", DAY_A, predictions(DAY_A))
    with pytest.raises(WarehouseError, match="missing columns"):
        wh.write_partition("predictions_daily", DAY_A, predictions(DAY_A).drop(columns="score"))


def test_rejects_changed_schema_on_existing_table(wh: DuckDBWarehouse) -> None:
    wh.write_partition("predictions_daily", DAY_A, predictions(DAY_A))
    with pytest.raises(WarehouseError, match="do not match"):
        wh.write_partition("predictions_daily", DAY_B, predictions(DAY_B).assign(extra=1.0))


def test_features_table_takes_feature_columns_from_first_write(wh: DuckDBWarehouse) -> None:
    df = pd.DataFrame(
        {
            "score_date": [DAY_A] * 3,
            "TransactionID": [1, 2, 3],
            "card_uid": ["a", "b", None],
            "TransactionAmt": [1.5, 2.5, 3.5],
            "txn_count_24h": [0, 1, 2],
            "ProductCD": ["W", "C", None],
        }
    )
    wh.write_partition("features_daily", DAY_A, df)
    out = wh.read_sql("SELECT * FROM features_daily ORDER BY TransactionID")
    assert list(out.columns) == list(df.columns)
    assert out["txn_count_24h"].tolist() == [0, 1, 2]
    assert out["ProductCD"].isna().tolist() == [False, False, True]


def test_empty_frame_clears_partition(wh: DuckDBWarehouse) -> None:
    wh.write_partition("predictions_daily", DAY_A, predictions(DAY_A, 3))
    assert wh.write_partition("predictions_daily", DAY_A, predictions(DAY_A, 0)) == 0
    assert not wh.partition_exists("predictions_daily", DAY_A)


def test_drift_table_has_expected_columns(wh: DuckDBWarehouse) -> None:
    df = pd.DataFrame(
        {
            "score_date": [DAY_A],
            "feature": ["transaction_amt"],
            "psi": [0.05],
            "status": ["ok"],
            "simulated": [False],
        }
    )
    assert wh.write_partition("drift_daily", DAY_A, df) == 1


def test_factory_returns_duckdb_for_default_config(tmp_path: Path) -> None:
    from riskplat.config import load_config

    cfg = load_config(env={}).model_copy(update={"root": tmp_path})
    backend = get_warehouse(cfg)
    assert isinstance(backend, DuckDBWarehouse)
    assert backend.path == tmp_path / "data" / "warehouse.duckdb"


def test_read_only_reads_but_never_writes_or_creates(tmp_path: Path) -> None:
    path = tmp_path / "wh.duckdb"
    DuckDBWarehouse(path).write_partition("predictions_daily", DAY_A, predictions(DAY_A, 3))
    before = path.read_bytes()
    ro = DuckDBWarehouse(path, read_only=True)
    assert len(stored(ro, DAY_A)) == 3
    assert ro.partition_exists("predictions_daily", DAY_A)
    with pytest.raises(WarehouseError, match="read-only"):
        ro.write_partition("predictions_daily", DAY_B, predictions(DAY_B))
    assert path.read_bytes() == before

    missing = DuckDBWarehouse(tmp_path / "sub" / "none.duckdb", read_only=True)
    with pytest.raises(WarehouseError, match="does not exist"):
        missing.read_sql("SELECT 1")
    assert not (tmp_path / "sub").exists()
