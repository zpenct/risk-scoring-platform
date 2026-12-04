"""BigQuery backend against a fake client: no network, no credentials."""

from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd
import pytest

pytest.importorskip("google.cloud.bigquery", reason='needs the extra: pip install -e ".[bigquery]"')
from google.api_core.exceptions import NotFound  # noqa: E402
from google.cloud import bigquery  # noqa: E402

from riskplat.config import load_config  # noqa: E402
from riskplat.warehouse import Warehouse, WarehouseError, get_warehouse  # noqa: E402
from riskplat.warehouse.bigquery_wh import BigQueryWarehouse  # noqa: E402
from riskplat.warehouse.bq_check import SCRATCH_SPEC, SCRATCH_TABLE, run_check  # noqa: E402

DAY = date(2018, 4, 30)
OTHER = date(2018, 5, 1)


class FakeJob:
    def result(self) -> None:
        return None


class FakeQueryJob:
    def __init__(self, frame: pd.DataFrame) -> None:
        self.frame = frame

    def to_dataframe(self) -> pd.DataFrame:
        return self.frame.copy()


class FakeClient:
    """Keeps tables and partitions in memory and honours the write disposition."""

    def __init__(self) -> None:
        self.tables: dict[str, Any] = {}
        self.partitions: dict[str, pd.DataFrame] = {}
        self.loads: list[tuple[pd.DataFrame, str, Any]] = []
        self.queries: list[tuple[str, Any]] = []
        self.deleted: list[str] = []
        self.query_result = pd.DataFrame({"n": [3]})
        self.dataset_exists = True

    def get_table(self, table_id: str) -> Any:
        if table_id not in self.tables:
            raise NotFound(table_id)
        return self.tables[table_id]

    def create_table(self, table: Any) -> Any:
        if not self.dataset_exists:
            raise NotFound("dataset")
        self.tables[
            table.full_table_id or f"{table.project}.{table.dataset_id}.{table.table_id}"
        ] = table
        return table

    def load_table_from_dataframe(
        self, df: pd.DataFrame, destination: str, job_config: Any
    ) -> FakeJob:
        self.loads.append((df, destination, job_config))
        if job_config.write_disposition == bigquery.WriteDisposition.WRITE_TRUNCATE:
            self.partitions[destination] = df.copy()
        else:
            old = self.partitions.get(destination, df.iloc[0:0])
            self.partitions[destination] = pd.concat([old, df], ignore_index=True)
        return FakeJob()

    def delete_table(self, table_id: str, not_found_ok: bool = False) -> None:
        self.deleted.append(table_id)
        self.partitions.pop(table_id, None)
        self.tables.pop(table_id, None)

    def query(self, sql: str, job_config: Any = None) -> FakeQueryJob:
        self.queries.append((sql, job_config))
        return FakeQueryJob(self.query_result)

    def insert_rows_json(self, *args: object, **kwargs: object) -> None:
        raise AssertionError("streaming inserts must not be used (not available in the sandbox)")

    insert_rows = insert_rows_json


def predictions(day: date, n: int = 4) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "score_date": [day] * n,
            "TransactionID": list(range(n)),
            "score": [0.1] * n,
            "decision": ["allow"] * n,
            "model_version": ["v1"] * n,
            "threshold": [0.5] * n,
            "scored_at": pd.to_datetime(["2018-04-30"] * n),
        }
    )


@pytest.fixture
def client() -> FakeClient:
    return FakeClient()


@pytest.fixture
def wh(client: FakeClient) -> BigQueryWarehouse:
    return BigQueryWarehouse(client, "proj", "risk_scoring")


def test_implements_protocol(wh: BigQueryWarehouse) -> None:
    assert isinstance(wh, Warehouse)


def test_write_uses_partition_decorator_and_write_truncate(
    wh: BigQueryWarehouse, client: FakeClient
) -> None:
    assert wh.write_partition("predictions_daily", DAY, predictions(DAY)) == 4
    _, destination, job_config = client.loads[0]
    assert destination == "proj.risk_scoring.predictions_daily$20180430"
    assert job_config.write_disposition == bigquery.WriteDisposition.WRITE_TRUNCATE


def test_same_date_twice_leaves_one_copy(wh: BigQueryWarehouse, client: FakeClient) -> None:
    wh.write_partition("predictions_daily", DAY, predictions(DAY))
    wh.write_partition("predictions_daily", DAY, predictions(DAY))
    assert len(client.partitions["proj.risk_scoring.predictions_daily$20180430"]) == 4
    assert len(client.loads) == 2


def test_other_dates_use_their_own_partition(wh: BigQueryWarehouse, client: FakeClient) -> None:
    wh.write_partition("predictions_daily", DAY, predictions(DAY))
    wh.write_partition("predictions_daily", OTHER, predictions(OTHER, 2))
    assert set(client.partitions) == {
        "proj.risk_scoring.predictions_daily$20180430",
        "proj.risk_scoring.predictions_daily$20180501",
    }


def test_table_is_created_day_partitioned_on_score_date_once(
    wh: BigQueryWarehouse, client: FakeClient
) -> None:
    wh.write_partition("predictions_daily", DAY, predictions(DAY))
    wh.write_partition("predictions_daily", OTHER, predictions(OTHER))
    table = client.tables["proj.risk_scoring.predictions_daily"]
    assert table.time_partitioning.field == "score_date"
    assert table.time_partitioning.type_ == bigquery.TimePartitioningType.DAY
    types = {f.name: f.field_type for f in table.schema}
    assert types["score_date"] == "DATE"
    assert types["TransactionID"] == "INT64"
    assert types["scored_at"] == "TIMESTAMP"
    assert len(client.tables) == 1


def test_loaded_frame_has_utc_timestamps_and_python_dates(
    wh: BigQueryWarehouse, client: FakeClient
) -> None:
    wh.write_partition("predictions_daily", DAY, predictions(DAY))
    loaded = client.loads[0][0]
    assert str(loaded["scored_at"].dt.tz) == "UTC"
    assert loaded["score_date"].iloc[0] == DAY


def test_features_table_schema_comes_from_the_frame(
    wh: BigQueryWarehouse, client: FakeClient
) -> None:
    frame = pd.DataFrame(
        {
            "score_date": [DAY],
            "TransactionID": [1],
            "card_uid": ["a"],
            "TransactionAmt": [2.5],
            "txn_count_24h": [0],
        }
    )
    wh.write_partition("features_daily", DAY, frame)
    names = [f.name for f in client.tables["proj.risk_scoring.features_daily"].schema]
    assert names == list(frame.columns)


def test_schema_change_is_rejected(wh: BigQueryWarehouse) -> None:
    wh.write_partition("predictions_daily", DAY, predictions(DAY))
    with pytest.raises(WarehouseError, match="do not match"):
        wh.write_partition("predictions_daily", OTHER, predictions(OTHER).drop(columns="score"))


def test_rows_for_another_date_are_rejected(wh: BigQueryWarehouse, client: FakeClient) -> None:
    with pytest.raises(WarehouseError, match="score_date"):
        wh.write_partition("predictions_daily", OTHER, predictions(DAY))
    assert client.loads == []


def test_unknown_table_is_rejected(wh: BigQueryWarehouse) -> None:
    with pytest.raises(WarehouseError, match="Unknown table"):
        wh.write_partition("nope", DAY, predictions(DAY))


def test_empty_frame_drops_the_partition_without_dml(
    wh: BigQueryWarehouse, client: FakeClient
) -> None:
    assert wh.write_partition("predictions_daily", DAY, predictions(DAY, 0)) == 0
    assert client.deleted == ["proj.risk_scoring.predictions_daily$20180430"]
    assert client.loads == []


def test_missing_dataset_gives_an_actionable_error(
    wh: BigQueryWarehouse, client: FakeClient
) -> None:
    client.dataset_exists = False
    with pytest.raises(WarehouseError, match="Dataset proj.risk_scoring does not exist"):
        wh.write_partition("predictions_daily", DAY, predictions(DAY))


def test_read_sql_rewrites_parameters_and_table_names(
    wh: BigQueryWarehouse, client: FakeClient
) -> None:
    out = wh.read_sql(
        "SELECT * FROM predictions_daily WHERE score_date = $day AND score >= $min",
        {"day": DAY, "min": 0.5},
    )
    sql, job_config = client.queries[0]
    assert sql == (
        "SELECT * FROM `proj.risk_scoring.predictions_daily` "
        "WHERE score_date = @day AND score >= @min"
    )
    params = {p.name: (p.type_, p.value) for p in job_config.query_parameters}
    assert params == {"day": ("DATE", DAY), "min": ("FLOAT64", 0.5)}
    assert list(out.columns) == ["n"]


def test_read_sql_returns_naive_utc_timestamps(wh: BigQueryWarehouse, client: FakeClient) -> None:
    client.query_result = pd.DataFrame(
        {"scored_at": pd.to_datetime(["2018-04-30"]).tz_localize("UTC")}
    )
    out = wh.read_sql("SELECT scored_at FROM predictions_daily")
    assert out["scored_at"].dt.tz is None


def test_partition_exists(wh: BigQueryWarehouse, client: FakeClient) -> None:
    client.query_result = pd.DataFrame({"n": [5]})
    assert wh.partition_exists("predictions_daily", DAY)
    client.query_result = pd.DataFrame({"n": [0]})
    assert not wh.partition_exists("predictions_daily", DAY)


def test_partition_exists_is_false_when_the_table_is_missing(wh: BigQueryWarehouse) -> None:
    def raise_not_found(*args: object, **kwargs: object) -> None:
        raise NotFound("table")

    wh.client.query = raise_not_found  # type: ignore[method-assign]
    assert not wh.partition_exists("predictions_daily", DAY)


# Configuration errors name what is missing


def test_factory_without_project_names_gcp_project() -> None:
    cfg = load_config(env={"WAREHOUSE_BACKEND": "bigquery"})
    with pytest.raises(WarehouseError, match="GCP_PROJECT"):
        get_warehouse(cfg)


def test_missing_key_file_names_the_variable(tmp_path: Path) -> None:
    cfg = load_config(
        env={
            "WAREHOUSE_BACKEND": "bigquery",
            "GCP_PROJECT": "proj",
            "GOOGLE_APPLICATION_CREDENTIALS": str(tmp_path / "missing.json"),
        }
    )
    with pytest.raises(WarehouseError, match="GOOGLE_APPLICATION_CREDENTIALS"):
        get_warehouse(cfg)


def test_no_credentials_at_all_explains_both_options(monkeypatch: pytest.MonkeyPatch) -> None:
    from google.auth.exceptions import DefaultCredentialsError

    def no_credentials(*args: object, **kwargs: object) -> None:
        raise DefaultCredentialsError("none found")

    monkeypatch.setattr(bigquery, "Client", no_credentials)
    cfg = load_config(env={"WAREHOUSE_BACKEND": "bigquery", "GCP_PROJECT": "proj"})
    with pytest.raises(WarehouseError, match="GOOGLE_APPLICATION_CREDENTIALS.*gcloud auth"):
        get_warehouse(cfg)


# The live smoke test logic, run against the fake


def test_bq_check_logic_passes_on_a_correct_backend_and_cleans_up(client: FakeClient) -> None:
    wh = BigQueryWarehouse(client, "proj", "risk_scoring", {SCRATCH_TABLE: SCRATCH_SPEC})
    client.query_result = pd.DataFrame({"n": [3]})
    run_check(wh, DAY)
    assert len(client.loads) == 2
    assert client.deleted == [f"proj.risk_scoring.{SCRATCH_TABLE}"]


def test_bq_check_fails_when_duplicates_would_remain(client: FakeClient) -> None:
    wh = BigQueryWarehouse(client, "proj", "risk_scoring", {SCRATCH_TABLE: SCRATCH_SPEC})
    client.query_result = pd.DataFrame({"n": [6]})  # what an appending backend would show
    with pytest.raises(AssertionError, match="6 rows"):
        run_check(wh, DAY)
    assert client.deleted  # cleaned up even though the check failed
