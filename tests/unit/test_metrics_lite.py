"""/metrics-lite counters, latency percentiles and the request log line."""

from __future__ import annotations

import logging
import time
from typing import Any

import numpy as np
import pytest
from tests.conftest import SmallWorld

pytest.importorskip("fastapi")
pytest.importorskip("httpx2")

import redis  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from riskplat.serving.app import create_app  # noqa: E402
from riskplat.serving.metrics import Metrics  # noqa: E402
from riskplat.serving.schemas import payload_from_row  # noqa: E402
from riskplat.serving.scorer import Scorer  # noqa: E402


class FlakyRedis:
    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.broken = False

    def __getattr__(self, name: str) -> Any:
        if self.broken:

            def fail(*args: Any, **kwargs: Any) -> Any:
                raise redis.ConnectionError("Redis is down")

            return fail
        return getattr(self.inner, name)


def payloads(small_world: SmallWorld, n: int, start: int = 0) -> list[dict]:
    return [payload_from_row(small_world.raw.iloc[start + i]) for i in range(n)]


# Counters


def test_counters_match_a_scripted_sequence_exactly(
    small_world: SmallWorld, fake_redis: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = small_world.cfg.model_copy(update={"inference_timeout_ms": 50})
    scorer = Scorer.load(cfg)
    flaky = FlakyRedis(fake_redis)
    distinct = payloads(small_world, 12)
    with TestClient(create_app(cfg, scorer=scorer, redis_client=flaky)) as client:
        # 1. six new requests (misses) and four repeats of the first two (hits)
        for body in distinct[:6]:
            assert client.post("/score", json=body).json()["cached"] is False
        for body in [distinct[0], distinct[1], distinct[0], distinct[1]]:
            assert client.post("/score", json=body).json()["cached"] is True
        # 2. two invalid requests (422)
        assert client.post("/score", json={"transaction_id": 1}).status_code == 422
        assert client.post("/score", json={**distinct[2], "extra": 1}).status_code == 422
        # 3. Redis goes away: three new requests are answered degraded
        flaky.broken = True
        for body in distinct[6:9]:
            response = client.post("/score", json=body).json()
            assert response["degraded"] is True
        flaky.broken = False
        # 4. one request over the inference budget (503)
        original = scorer.score

        def slow(*args: Any, **kwargs: Any) -> Any:
            time.sleep(0.3)
            return original(*args, **kwargs)

        monkeypatch.setattr(scorer, "score", slow)
        assert client.post("/score", json=distinct[10]).status_code == 503
        monkeypatch.setattr(scorer, "score", original)
        snapshot = client.get("/metrics-lite").json()

    assert snapshot["requests_total"] == 6 + 4 + 2 + 3 + 1
    assert snapshot["scored_requests"] == 6 + 4 + 3
    assert snapshot["errors_by_status"] == {"422": 2, "503": 1}
    assert snapshot["cache_hits"] == 4
    assert snapshot["cache_misses"] == 6 + 3
    assert snapshot["cache_hit_rate"] == pytest.approx(4 / 13)
    assert snapshot["degraded_requests"] == 3
    assert snapshot["latency_ms"]["window_requests"] == 16


def test_metrics_endpoint_starts_empty(small_world: SmallWorld, fake_redis: Any) -> None:
    with TestClient(create_app(small_world.cfg, redis_client=fake_redis)) as client:
        snapshot = client.get("/metrics-lite").json()
    assert snapshot["requests_total"] == 0
    assert snapshot["errors_by_status"] == {}
    assert snapshot["cache_hit_rate"] is None
    assert snapshot["latency_ms"]["p95"] is None


def test_other_endpoints_are_not_counted(small_world: SmallWorld, fake_redis: Any) -> None:
    with TestClient(create_app(small_world.cfg, redis_client=fake_redis)) as client:
        for path in ("/healthz", "/readyz", "/metrics-lite", "/docs"):
            client.get(path)
        assert client.get("/metrics-lite").json()["requests_total"] == 0


def test_no_model_503_is_counted(small_world: SmallWorld, tmp_path: Any, fake_redis: Any) -> None:
    paths = small_world.cfg.paths.model_copy(update={"models": "empty_models"})
    cfg = small_world.cfg.model_copy(update={"root": tmp_path, "paths": paths})
    with TestClient(create_app(cfg, redis_client=fake_redis)) as client:
        client.post("/score", json=payloads(small_world, 1)[0])
        snapshot = client.get("/metrics-lite").json()
    assert snapshot["errors_by_status"] == {"503": 1}
    assert snapshot["scored_requests"] == 0


# Latency percentiles


def test_percentiles_over_the_rolling_window() -> None:
    metrics = Metrics(latency_window=100)
    for value in range(1, 101):
        metrics.record_request(200, float(value))
    latency = metrics.snapshot()["latency_ms"]
    expected = np.percentile(np.arange(1, 101), [50, 95, 99])
    assert (latency["p50"], latency["p95"], latency["p99"]) == pytest.approx(tuple(expected))
    assert latency["max"] == 100.0
    # Older values leave the window.
    for _ in range(100):
        metrics.record_request(200, 1.0)
    latency = metrics.snapshot()["latency_ms"]
    assert latency["p99"] == 1.0 and latency["max"] == 1.0 and latency["window_requests"] == 100
    assert metrics.snapshot()["requests_total"] == 200


def test_endpoint_reports_recorded_latency(small_world: SmallWorld, fake_redis: Any) -> None:
    with TestClient(create_app(small_world.cfg, redis_client=fake_redis)) as client:
        for body in payloads(small_world, 5):
            client.post("/score", json=body)
        latency = client.get("/metrics-lite").json()["latency_ms"]
    assert latency["window_requests"] == 5
    assert 0 < latency["p50"] <= latency["p95"] <= latency["p99"] <= latency["max"]


# Request log


def test_log_line_has_the_fields_and_no_request_body(
    small_world: SmallWorld, fake_redis: Any, caplog: pytest.LogCaptureFixture
) -> None:
    body = {
        **payloads(small_world, 1, start=40)[0],
        "p_emaildomain": "private-mail.example",
        "card4": "secretcard",
        "transaction_amt": 123456.789,
    }
    with TestClient(create_app(small_world.cfg, redis_client=fake_redis)) as client:
        with caplog.at_level(logging.INFO, logger="riskplat.serving.requests"):
            client.post("/score", json=body)  # miss
            client.post("/score", json=body)  # hit
            client.post("/score", json={"transaction_id": 99})  # 422
    lines = [r.getMessage() for r in caplog.records if r.name == "riskplat.serving.requests"]
    assert len(lines) == 3
    tid = body["transaction_id"]
    assert lines[0].startswith(
        f"score_request status=200 transaction_id={tid} model_version=v1 cached=False "
        "degraded=False latency_ms="
    )
    assert (
        f"status=200 transaction_id={tid} model_version=v1 cached=True degraded=False" in lines[1]
    )
    assert lines[2].startswith("score_request status=422 transaction_id=None model_version=None")
    everything = "\n".join(lines) + caplog.text
    for secret in ("private-mail.example", "secretcard", "123456.789", "card1"):
        assert secret not in everything
    assert "latency_ms=" in lines[0]
