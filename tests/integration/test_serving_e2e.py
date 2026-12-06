"""End-to-end behaviour of the scoring API with an in-memory Redis (no Docker, no network).

One story from the point of view of a caller: score, repeat, send garbage, watch the counters,
lose Redis and get it back.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from tests.conftest import SmallWorld

pytest.importorskip("fastapi")
pytest.importorskip("httpx2")

import redis  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from riskplat.features import compute_features  # noqa: E402
from riskplat.models.registry import load_model  # noqa: E402
from riskplat.serving.app import create_app  # noqa: E402
from riskplat.serving.redis_io import RedisGuard  # noqa: E402
from riskplat.serving.schemas import payload_from_row  # noqa: E402

EXAMPLE = Path(__file__).resolve().parents[2] / "docs" / "examples" / "score_request.json"


class FlakyRedis:
    """Delegates to ``inner`` unless ``broken`` is set."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.broken = False

    def __getattr__(self, name: str) -> Any:
        if self.broken:

            def fail(*args: Any, **kwargs: Any) -> Any:
                raise redis.ConnectionError("Redis is down")

            return fail
        return getattr(self.inner, name)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_caller_story(small_world: SmallWorld, fake_redis: Any) -> None:
    flaky = FlakyRedis(fake_redis)
    clock = FakeClock()
    guard = RedisGuard(timeout_s=1.0, cooldown_s=1.0, clock=clock)
    body = payload_from_row(small_world.raw.iloc[123])
    app = create_app(small_world.cfg, redis_client=flaky, redis_guard=guard)
    with TestClient(app) as client:
        # Ready, with Redis up.
        ready = client.get("/readyz").json()
        assert (ready["status"], ready["redis"], ready["model_version"]) == ("ready", "up", "v1")

        # A valid request is scored, an identical one is answered from the cache.
        first = client.post("/score", json=body)
        assert first.status_code == 200
        first_body = first.json()
        assert (first_body["cached"], first_body["degraded"]) == (False, False)
        second_body = client.post("/score", json=body).json()
        assert second_body["cached"] is True
        assert second_body["score"] == first_body["score"]
        assert second_body["decision"] == first_body["decision"]

        # A bad request is rejected with field-level detail and does not disturb anything.
        bad = client.post("/score", json={**body, "transaction_amt": "a lot", "oops": 1})
        assert bad.status_code == 422
        located = {tuple(item["loc"]) for item in bad.json()["detail"]}
        assert {("body", "transaction_amt"), ("body", "oops")} <= located

        # Redis goes down: still 200, flagged degraded, readiness reports it but stays 200.
        flaky.broken = True
        other = {**body, "transaction_id": body["transaction_id"] + 1}
        degraded = client.post("/score", json=other)
        assert degraded.status_code == 200
        assert degraded.json()["degraded"] is True
        assert degraded.json()["cached"] is False
        ready = client.get("/readyz")
        assert ready.status_code == 200 and ready.json()["redis"] == "down"
        assert client.get("/healthz").status_code == 200

        # Redis comes back: the next trial after the cooldown works and the answer is exact again.
        flaky.broken = False
        clock.now += 1.5
        recovered = client.post("/score", json=other).json()
        assert (recovered["degraded"], recovered["cached"]) == (False, False)
        assert client.post("/score", json=other).json()["cached"] is True

        # The counters tell the same story.
        counters = client.get("/metrics-lite").json()
    assert counters["requests_total"] == 6
    assert counters["scored_requests"] == 5
    assert counters["errors_by_status"] == {"422": 1}
    assert counters["cache_hits"] == 2
    assert counters["cache_misses"] == 3
    assert counters["degraded_requests"] == 1
    assert counters["latency_ms"]["window_requests"] == 6


def test_a_card_remembers_its_earlier_transactions(
    small_world: SmallWorld, fake_redis: Any
) -> None:
    """The second transaction of a card sees the first one, exactly as in the batch features."""
    raw = small_world.raw
    batch = compute_features(raw)
    row = int((batch["txn_count_24h"] > 0).to_numpy().nonzero()[0][0])
    uid = batch["card_uid"].iloc[row]
    history = raw[
        (batch["card_uid"] == uid) & (raw["TransactionDT"] < raw["TransactionDT"].iloc[row])
    ]
    expected = load_model("v1", small_world.cfg.models_dir).score(batch.iloc[[row]])[0]
    with TestClient(create_app(small_world.cfg, redis_client=fake_redis)) as client:
        for _, earlier in history.sort_values("TransactionDT").iterrows():
            assert client.post("/score", json=payload_from_row(earlier)).status_code == 200
        online = client.post("/score", json=payload_from_row(raw.iloc[row])).json()
    assert online["score"] == pytest.approx(expected, abs=1e-9)


def test_the_documented_request_example_works(small_world: SmallWorld, fake_redis: Any) -> None:
    """``docs/examples/score_request.json`` is what docs/SERVING.md sends with curl."""
    example = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    with TestClient(create_app(small_world.cfg, redis_client=fake_redis)) as client:
        response = client.post("/score", json=example)
        assert client.get("/docs").status_code == 200
    assert response.status_code == 200
    assert set(response.json()) == {
        "transaction_id", "score", "decision", "model_version", "cached", "degraded"
    }  # fmt: skip
    assert response.json()["transaction_id"] == example["transaction_id"]
