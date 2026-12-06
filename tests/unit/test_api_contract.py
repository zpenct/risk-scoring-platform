"""API contract: valid and invalid requests, missing model, and online == batch scores."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from tests.conftest import SmallWorld

pytest.importorskip("fastapi")
pytest.importorskip("httpx2")

from fastapi.testclient import TestClient  # noqa: E402

from riskplat.features import MODEL_FEATURES, compute_features  # noqa: E402
from riskplat.models.registry import load_model  # noqa: E402
from riskplat.serving.app import create_app  # noqa: E402
from riskplat.serving.cache import ScoreCache  # noqa: E402
from riskplat.serving.history import InMemoryHistory  # noqa: E402
from riskplat.serving.schemas import ScoreRequest, payload_from_row  # noqa: E402
from riskplat.serving.scorer import Scorer  # noqa: E402
from riskplat.serving.service import ScoringService  # noqa: E402

RESPONSE_FIELDS = {"transaction_id", "score", "decision", "model_version", "cached", "degraded"}


@pytest.fixture
def client(small_world: SmallWorld, fake_redis: Any) -> Iterator[TestClient]:
    with TestClient(create_app(small_world.cfg, redis_client=fake_redis)) as test_client:
        yield test_client


@pytest.fixture
def payload(small_world: SmallWorld) -> dict:
    return payload_from_row(small_world.raw.iloc[100])


def test_valid_request_returns_all_response_fields(client: TestClient, payload: dict) -> None:
    response = client.post("/score", json=payload)
    assert response.status_code == 200
    body = response.json()
    assert set(body) == RESPONSE_FIELDS
    assert body["transaction_id"] == payload["transaction_id"]
    assert 0.0 <= body["score"] <= 1.0
    assert body["decision"] in {"allow", "block"}
    assert body["model_version"] == "v1"
    assert body["cached"] is False
    assert body["degraded"] is False


def test_documented_example_is_accepted(client: TestClient) -> None:
    """The request in docs/ARCHITECTURE.md section 8 must be valid as written."""
    example = {
        "transaction_id": 3000001,
        "transaction_dt": 15811131,
        "transaction_amt": 59.0,
        "product_cd": "W",
        "card1": 13926, "card2": 361.0, "card3": 150.0, "card4": "visa", "card5": 142.0,
        "card6": "credit", "addr1": 315.0, "addr2": 87.0,
        "p_emaildomain": "gmail.com", "r_emaildomain": None,
        "c1": 1, "c2": 1, "c4": 0, "c5": 0, "c6": 1, "c7": 0, "c8": 0, "c9": 1, "c10": 0,
        "c11": 1, "c12": 0, "c13": 1, "c14": 1,
        "d1": 14.0, "d2": None, "d3": 13.0, "d4": 0.0, "d10": 13.0, "d15": 0.0,
        "device_type": "desktop",
    }  # fmt: skip
    assert client.post("/score", json=example).status_code == 200


def test_nullable_fields_may_be_null_or_omitted(client: TestClient, payload: dict) -> None:
    nullable = [
        "card2", "card3", "card4", "card5", "card6", "addr1", "addr2", "p_emaildomain",
        "r_emaildomain", "d1", "d2", "d3", "d4", "d10", "d15", "device_type",
    ]  # fmt: skip
    as_null = {**payload, **dict.fromkeys(nullable)}
    omitted = {k: v for k, v in payload.items() if k not in nullable}
    assert client.post("/score", json=as_null).status_code == 200
    assert client.post("/score", json=omitted).status_code == 200


def _error_locations(response) -> list[tuple]:
    return [tuple(item["loc"]) for item in response.json()["detail"]]


def test_missing_required_field_is_422_with_field_detail(client: TestClient, payload: dict) -> None:
    del payload["transaction_amt"]
    response = client.post("/score", json=payload)
    assert response.status_code == 422
    assert ("body", "transaction_amt") in _error_locations(response)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("transaction_amt", "59.0"),  # text instead of a number
        ("transaction_amt", 0),  # must be positive
        ("transaction_amt", -5.0),
        ("transaction_id", 1.5),
        ("transaction_dt", -1),
        ("card1", "13926"),
        ("c1", None),  # never empty in the data
        ("c1", -1),
        ("product_cd", 7),
        ("product_cd", ""),
        ("card4", "x" * 1000),
        ("d1", "n/a"),
    ],
)
def test_wrong_value_is_422(client: TestClient, payload: dict, field: str, value: object) -> None:
    payload[field] = value
    response = client.post("/score", json=payload)
    assert response.status_code == 422
    assert ("body", field) in _error_locations(response)


def test_extra_field_is_422(client: TestClient, payload: dict) -> None:
    payload["is_fraud"] = 1
    response = client.post("/score", json=payload)
    assert response.status_code == 422
    assert ("body", "is_fraud") in _error_locations(response)


def test_not_json_object_is_422(client: TestClient) -> None:
    assert client.post("/score", content=b"not json").status_code == 422
    assert client.post("/score", json=[1, 2]).status_code == 422


def test_no_model_returns_503(
    tmp_path: Path, small_world: SmallWorld, payload: dict, fake_redis: Any
) -> None:
    paths = small_world.cfg.paths.model_copy(update={"models": "empty_models"})
    cfg = small_world.cfg.model_copy(update={"root": tmp_path, "paths": paths})
    with TestClient(create_app(cfg, redis_client=fake_redis)) as test_client:
        score = test_client.post("/score", json=payload)
        assert score.status_code == 503
        assert "make train" in score.json()["detail"]
        assert test_client.get("/readyz").status_code == 503
        assert test_client.get("/healthz").status_code == 200


def test_health_and_readiness(client: TestClient) -> None:
    assert client.get("/healthz").json() == {"status": "ok"}
    ready = client.get("/readyz")
    assert ready.status_code == 200
    assert ready.json()["model_version"] == "v1"


def test_openapi_docs_are_available(client: TestClient) -> None:
    assert client.get("/docs").status_code == 200
    schema = client.get("/openapi.json").json()
    assert "/score" in schema["paths"]
    assert schema["components"]["schemas"]["ScoreRequest"]["additionalProperties"] is False


def test_inference_over_budget_returns_503(
    small_world: SmallWorld, payload: dict, monkeypatch: pytest.MonkeyPatch, fake_redis: Any
) -> None:
    cfg = small_world.cfg.model_copy(update={"inference_timeout_ms": 20})
    scorer = Scorer.load(cfg)

    def slow(*args: object, **kwargs: object) -> None:
        time.sleep(0.5)

    monkeypatch.setattr(scorer, "score", slow)
    with TestClient(create_app(cfg, scorer=scorer, redis_client=fake_redis)) as test_client:
        response = test_client.post("/score", json=payload)
    assert response.status_code == 503
    assert "20 ms" in response.json()["detail"]


# Online scores equal batch scores


def _history_before(raw: pd.DataFrame, uids: pd.Series, row: int) -> dict:
    """Events of the same card strictly before ``row`` (what Redis would hold)."""
    mask = (uids == uids.iloc[row]) & (raw["TransactionDT"] < raw["TransactionDT"].iloc[row])
    earlier = raw[mask]
    return {
        uids.iloc[row]: list(
            zip(earlier["TransactionDT"].astype(float), earlier["TransactionAmt"], strict=True)
        )
    }


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_online_score_equals_batch_score(small_world: SmallWorld, version: str) -> None:
    raw = small_world.raw
    cfg = small_world.cfg
    bundle = load_model(version, cfg.models_dir)
    batch_features = compute_features(raw)
    batch_scores = bundle.score(batch_features)
    uids = batch_features["card_uid"]

    scorer = Scorer.load(cfg, version)
    # Rows from the test period, plus rows of cards that have history (count > 0).
    has_history = np.flatnonzero(batch_features["txn_count_24h"].to_numpy() > 0)
    rows = [int(i) for i in has_history[:: max(1, len(has_history) // 40)]][:40]
    assert len(rows) >= 20
    rows += [int(i) for i in np.flatnonzero(batch_features["txn_count_24h"].to_numpy() == 0)[:10]]
    for row in rows:
        request = ScoreRequest.model_validate(payload_from_row(raw.iloc[row]))
        result = scorer.score(request, _history_before(raw, uids, row))
        assert abs(result.score - batch_scores[row]) < 1e-9, f"row {row}"
        assert result.model_version == version


def test_api_replay_of_whole_cards_equals_batch(small_world: SmallWorld, fake_redis: Any) -> None:
    """Send every transaction of a few cards in time order; the in-process history must give the
    same features and therefore the same scores as the batch path."""
    raw = small_world.raw
    cfg = small_world.cfg
    batch_features = compute_features(raw)
    batch_scores = pd.Series(
        load_model("v1", cfg.models_dir).score(batch_features), index=raw.index
    )
    busiest = batch_features["card_uid"].value_counts().index[:4]
    chosen = raw[batch_features["card_uid"].isin(busiest)].sort_values(
        ["TransactionDT", "TransactionID"]
    )
    assert len(chosen) > 50
    max_difference = 0.0
    with TestClient(create_app(cfg, redis_client=fake_redis)) as test_client:
        for index, row in chosen.iterrows():
            response = test_client.post("/score", json=payload_from_row(row))
            assert response.status_code == 200
            max_difference = max(
                max_difference, abs(response.json()["score"] - batch_scores[index])
            )
    assert max_difference < 1e-9
    assert set(MODEL_FEATURES) <= set(batch_features.columns)


@pytest.mark.parametrize("position", [0, 100, 500, 1234])
def test_request_frame_equals_the_dataset_row(small_world: SmallWorld, position: int) -> None:
    """The one-row frame must look exactly like a row of the training table (columns, dtypes,
    missing values), otherwise the shared feature code would see different input online."""
    raw = small_world.raw
    request = ScoreRequest.model_validate(payload_from_row(raw.iloc[position]))
    frame = request.to_frame()
    expected = raw.iloc[[position]][list(frame.columns)].reset_index(drop=True)
    pd.testing.assert_frame_equal(frame, expected, check_dtype=True)
    assert request.to_frame() is frame  # built once per request


@pytest.mark.parametrize("version", ["v1", "v2"])
def test_warm_up_runs_for_every_model_type(small_world: SmallWorld, version: str) -> None:
    Scorer.load(small_world.cfg, version).warm_up()


def test_service_scores_do_not_depend_on_other_requests(
    small_world: SmallWorld, fake_redis: Any
) -> None:
    """Scoring the same transaction twice (history already contains it) gives the same score,
    because events at the same timestamp never count for each other."""
    cfg = small_world.cfg
    cache = ScoreCache(fake_redis, enabled=False, ttl_seconds=cfg.cache_ttl_seconds)
    service = ScoringService(cfg, Scorer.load(cfg), InMemoryHistory(), cache)
    request = ScoreRequest.model_validate(payload_from_row(small_world.raw.iloc[500]))
    first = service.score(request)
    second = service.score(request)
    service.close()
    assert first.score == second.score
