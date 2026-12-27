"""Dashboard data layer and scoring playground (no Streamlit needed)."""

from __future__ import annotations

import hashlib
from datetime import date
from pathlib import Path

import pytest

from riskplat.config import Config, load_config
from riskplat.models.registry import read_metadata
from riskplat.serving.schemas import ScoreRequest
from riskplat.serving.scorer import Scorer
from riskplat.ui import data

pytest.importorskip("fakeredis")
pytest.importorskip("fastapi")

LAST_DAY = date(2017, 12, 20)


def _checksums(cfg: Config) -> dict[str, str]:
    files = [cfg.warehouse_path, *sorted(p for p in cfg.models_dir.rglob("*") if p.is_file())]
    return {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}


@pytest.fixture(scope="module")
def tools(scored_world: Config):
    return data.open_tools(scored_world)


def test_overview_counts_the_warehouse(scored_world: Config, tools) -> None:
    overview = data.overview(scored_world, tools)
    stored = tools.warehouse.read_sql(
        "SELECT count(*) AS n, sum(CASE WHEN decision = 'block' THEN 1 ELSE 0 END) AS b "
        "FROM predictions_daily"
    )
    assert overview.problems == []
    assert overview.current_model == "v1"
    assert overview.model_data_source == "synthetic"
    assert overview.model_versions == ["v1", "v2"]
    assert (overview.first_day, overview.last_day) == (date(2017, 12, 16), LAST_DAY)
    assert overview.days_scored == 5
    assert overview.drift_days == 5
    assert overview.simulated_days == 2
    assert overview.rows_scored == int(stored.loc[0, "n"])
    assert overview.rows_blocked == int(stored.loc[0, "b"])
    assert 0 < overview.rows_blocked < overview.rows_scored


def test_daily_totals_agree_with_the_agent_tool(tools) -> None:
    daily = data.daily_totals(tools)
    assert list(daily["score_date"])[-1] == LAST_DAY
    last = daily.iloc[-1]
    tool = tools.list_risky_transactions(str(LAST_DAY), 1)
    assert (last["scored"], last["blocked"]) == (tool["total_scored"], tool["total_blocked"])
    assert last["block_rate"] == pytest.approx(last["blocked"] / last["scored"])
    assert set(daily["model_version"]) == {"v1"}


def test_drift_rows_label_the_simulated_days(tools) -> None:
    drift = data.drift_rows(tools)
    simulated_days = sorted(drift.loc[drift["simulated"], "score_date"].unique())
    assert simulated_days == [date(2017, 12, 19), LAST_DAY]
    assert set(drift["status"]) <= {"ok", "warn", "critical"}


def test_model_table_matches_the_stored_metadata(scored_world: Config, tools) -> None:
    table = data.model_table(tools, ["v1", "v2", "v9"])
    assert sorted(set(table["version"])) == ["v1", "v2"]  # unknown versions are skipped
    for version in ("v1", "v2"):
        meta = read_metadata(version, scored_world.models_dir)
        rows = table[table["version"] == version].set_index("split")
        assert list(rows.index) == ["train", "val", "test"]
        assert rows.loc["test", "pr_auc"] == meta["metrics"]["test"]["pr_auc"]
        assert rows.loc["test", "threshold"] == meta["threshold"]
    assert table.loc[table["version"] == "v1", "current"].all()


def test_a_stored_transaction_becomes_a_valid_request(scored_world: Config, tools) -> None:
    top = tools.list_risky_transactions(str(LAST_DAY), 1)["transactions"][0]
    body = data.request_from_warehouse(tools, scored_world, top["transaction_id"], LAST_DAY)
    assert body is not None
    request = ScoreRequest.model_validate(body)
    assert request.transaction_id == top["transaction_id"]
    day_index = (LAST_DAY - scored_world.start_date).days
    assert request.transaction_dt // 86_400 == day_index
    assert data.request_from_warehouse(tools, scored_world, 1, LAST_DAY) is None


def test_an_empty_warehouse_gives_empty_tables_and_hints(tmp_path: Path) -> None:
    cfg = load_config(env={}).model_copy(update={"root": tmp_path})
    tools = data.open_tools(cfg)
    overview = data.overview(cfg, tools)
    assert overview.current_model is None
    assert not overview.has_batch_results
    assert any("make train" in p for p in overview.problems)
    assert any("make backfill" in p for p in overview.problems)
    assert data.daily_totals(tools).empty
    assert data.drift_rows(tools).empty
    assert data.model_table(tools, []).empty
    assert not cfg.warehouse_path.exists()  # read-only: nothing was created


def test_latest_report_and_example_request(scored_world: Config, tmp_path: Path) -> None:
    assert data.latest_report(scored_world, "nothing-here") is None
    folder = tmp_path / "reports" / "releases"
    folder.mkdir(parents=True)
    (folder / "a.md").write_text("old")
    cfg = scored_world.model_copy(update={"root": tmp_path})
    assert data.latest_report(cfg, "releases") == folder / "a.md"
    ScoreRequest.model_validate(data.example_request())


def test_demo_config_points_at_the_demo_folder(tmp_path: Path) -> None:
    with pytest.raises(data.DemoNotFoundError):
        data.demo_config_path(tmp_path)
    (tmp_path / data.DEMO_MARKER).write_text("x")
    path = data.demo_config_path(tmp_path)
    cfg = load_config(path, env={})
    assert cfg.root == tmp_path.resolve()
    assert cfg.models_dir == tmp_path.resolve() / "models"
    assert (cfg.data_source, cfg.warehouse_backend) == ("synthetic", "duckdb")


def test_the_data_layer_changes_nothing(scored_world: Config, tools) -> None:
    before = _checksums(scored_world)
    overview = data.overview(scored_world, tools)
    data.model_table(tools, overview.model_versions)
    data.daily_totals(tools)
    data.drift_rows(tools)
    data.request_from_warehouse(tools, scored_world, 0, LAST_DAY)
    assert _checksums(scored_world) == before


def test_playground_shows_cache_history_degraded_and_validation(scored_world: Config) -> None:
    from riskplat.ui.playground import Playground

    before = _checksums(scored_world)
    playground = Playground(scored_world)
    try:
        body = data.example_request()
        first = playground.score(body)
        assert first.status_code == 200
        assert not first.response["cached"] and not first.response["degraded"]
        assert first.features is not None and first.features["txn_count_24h"] == 0
        assert first.history_events == 0

        again = playground.score(body)
        assert again.response["cached"] is True
        assert again.response["score"] == first.response["score"]
        assert again.features is None

        follow = dict(body, transaction_id=body["transaction_id"] + 1)
        follow["transaction_dt"] = body["transaction_dt"] + 60
        second = playground.score(follow)
        assert second.history_events == 1
        assert second.features["txn_count_24h"] == 1

        playground.set_redis_down(True)
        down = playground.score(dict(body, transaction_id=body["transaction_id"] + 2))
        assert down.status_code == 200 and down.response["degraded"] is True
        playground.set_redis_down(False)
        back = playground.score(dict(body, transaction_id=body["transaction_id"] + 3))
        assert back.response["degraded"] is False

        bad = playground.score(dict(body, transaction_amt="a lot"))
        assert bad.status_code == 422 and bad.features is None

        stats = playground.metrics()
        assert stats["cache_hits"] == 1 and stats["degraded_requests"] == 1
    finally:
        playground.close()
    assert _checksums(scored_world) == before


def test_derived_features_come_from_the_shared_feature_module() -> None:
    from riskplat.features import compute_features
    from riskplat.ui.playground import Playground

    body = data.example_request()
    events = [(body["transaction_dt"] - 3600.0, 10.0), (body["transaction_dt"] - 7200.0, 30.0)]
    shown = Playground._derived_features(body, events)
    request = ScoreRequest.model_validate(body)
    expected = compute_features(request.to_frame(), {Scorer.card_uid(request): events})
    assert shown == {k: float(expected.iloc[0][k]) for k in shown}
    assert shown["txn_count_24h"] == 2
    assert shown["amt_ratio_to_card_mean"] == pytest.approx(body["transaction_amt"] / 20.0)
