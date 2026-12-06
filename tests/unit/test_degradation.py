"""Redis card history, and graceful degradation when Redis is broken, slow or gone."""

from __future__ import annotations

import socket
import time
from collections.abc import Iterator
from typing import Any

import pandas as pd
import pytest
from tests.conftest import SmallWorld

pytest.importorskip("fastapi")
pytest.importorskip("httpx2")

import redis  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from riskplat.features import compute_features  # noqa: E402
from riskplat.features.build import MEAN_WINDOW_SECONDS  # noqa: E402
from riskplat.models.registry import load_model  # noqa: E402
from riskplat.serving import history as history_module  # noqa: E402
from riskplat.serving.app import create_app  # noqa: E402
from riskplat.serving.history import RedisHistory, card_key  # noqa: E402
from riskplat.serving.redis_io import (  # noqa: E402
    RedisGuard,
    RequestState,
    make_redis_client,
)
from riskplat.serving.schemas import ScoreRequest, payload_from_row  # noqa: E402
from riskplat.serving.scorer import Scorer  # noqa: E402


class BrokenRedis:
    """Every command raises ``error``."""

    def __init__(self, error: Exception) -> None:
        self.error = error
        self.calls = 0

    def __getattr__(self, name: str) -> Any:
        def fail(*args: Any, **kwargs: Any) -> Any:
            self.calls += 1
            raise self.error

        return fail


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


class SlowRedis:
    """Every command blocks for ``delay`` seconds, like a name lookup that does not return."""

    def __init__(self, delay: float) -> None:
        self.delay = delay

    def __getattr__(self, name: str) -> Any:
        def slow(*args: Any, **kwargs: Any) -> Any:
            time.sleep(self.delay)
            raise redis.ConnectionError("never answered")

        return slow


class FakeClock:
    """A clock the test moves by hand (drives the circuit cooldown)."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def payload(small_world: SmallWorld) -> dict:
    return payload_from_row(small_world.raw.iloc[300])


@pytest.fixture
def silent_server() -> Iterator[int]:
    """A TCP port that accepts connections (kernel backlog) and never answers: Redis hung."""
    server = socket.socket()
    server.bind(("127.0.0.1", 0))
    server.listen(16)
    yield server.getsockname()[1]
    server.close()


def make_client(cfg: Any, redis_client: Any, guard: RedisGuard | None = None) -> TestClient:
    return TestClient(create_app(cfg, redis_client=redis_client, redis_guard=guard))


def reset_circuit(guard: RedisGuard) -> None:
    """Forget earlier failures (a warm-up request must not decide what a test measures)."""
    guard._skip_until = 0.0
    guard._tripped = False


# History in Redis


def test_online_features_equal_batch_features_for_replayed_history(
    small_world: SmallWorld, fake_redis: Any, redis_guard: RedisGuard
) -> None:
    """Replay whole cards in time order through RedisHistory: features equal the batch features."""
    raw = small_world.raw
    batch = compute_features(raw)
    busiest = batch["card_uid"].value_counts().index[:8]
    rows = raw[batch["card_uid"].isin(busiest)].sort_values(["TransactionDT", "TransactionID"])
    assert len(rows) > 100
    store = RedisHistory(fake_redis)
    state = RequestState(redis_guard)
    online = []
    for _, row in rows.iterrows():
        request = ScoreRequest.model_validate(payload_from_row(row))
        uid = Scorer.card_uid(request)
        events = store.get(uid, request.transaction_dt, state)
        online.append(compute_features(request.to_frame(), {uid: events}).iloc[0])
        store.append(
            uid, request.transaction_id, request.transaction_dt, request.transaction_amt, state
        )
    online_frame = pd.DataFrame(online).reset_index(drop=True)
    expected = batch.loc[rows.index].reset_index(drop=True)
    pd.testing.assert_frame_equal(online_frame, expected, check_dtype=False)
    assert (expected["txn_count_24h"] > 0).any()
    assert state.degraded is False


def test_history_get_returns_only_events_that_can_matter(
    fake_redis: Any, redis_guard: RedisGuard
) -> None:
    store = RedisHistory(fake_redis)
    state = RequestState(redis_guard)
    now = 10 * MEAN_WINDOW_SECONDS
    store.append("c", 1, now - MEAN_WINDOW_SECONDS - 1, 5.0, state)  # just outside the window
    store.append("c", 2, now - MEAN_WINDOW_SECONDS, 6.0, state)  # on the edge: kept
    store.append("c", 3, now - 10, 7.0, state)
    store.append("c", 4, now, 8.0, state)  # same time: not earlier
    store.append("c", 5, now + 10, 9.0, state)  # future
    got = store.get("c", now, state)
    assert got == [(now - MEAN_WINDOW_SECONDS, 6.0), (now - 10, 7.0)]
    assert store.get("other", now, state) == []


def test_history_append_is_idempotent_and_bounded(
    fake_redis: Any, redis_guard: RedisGuard, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(history_module, "HISTORY_MAX_EVENTS", 5)
    store = RedisHistory(fake_redis)
    state = RequestState(redis_guard)
    store.append("c", 1, 100.0, 1.0, state)
    store.append("c", 1, 100.0, 1.0, state)  # the same transaction scored twice
    assert fake_redis.zcard(card_key("c")) == 1
    for n in range(2, 12):
        store.append("c", n, 100.0 + n, float(n), state)
    assert fake_redis.zcard(card_key("c")) == 5
    kept = [ts for ts, _ in store.get("c", 1e6, state)]
    assert kept == [107.0, 108.0, 109.0, 110.0, 111.0]  # newest kept


def test_history_key_expires(fake_redis: Any, redis_guard: RedisGuard) -> None:
    store = RedisHistory(fake_redis)
    store.append("c", 1, 100.0, 1.0, RequestState(redis_guard))
    assert 0 < fake_redis.ttl(card_key("c")) <= history_module.HISTORY_KEY_TTL_SECONDS


def test_history_changes_the_score_through_the_api(
    small_world: SmallWorld, fake_redis: Any
) -> None:
    """A transaction sees the earlier ones of its card, so its score equals the batch score."""
    raw = small_world.raw
    batch = compute_features(raw)
    row = int((batch["txn_count_24h"] > 0).to_numpy().nonzero()[0][0])
    uid = batch["card_uid"].iloc[row]
    same_card = batch["card_uid"] == uid
    earlier = raw[same_card & (raw["TransactionDT"] < raw["TransactionDT"].iloc[row])]
    with make_client(small_world.cfg, fake_redis) as client:
        for _, previous in earlier.sort_values("TransactionDT").iterrows():
            client.post("/score", json=payload_from_row(previous))
        online = client.post("/score", json=payload_from_row(raw.iloc[row])).json()
    expected = load_model("v1", small_world.cfg.models_dir).score(batch.iloc[[row]])[0]
    assert online["score"] == pytest.approx(expected, abs=1e-9)
    assert online["degraded"] is False


# Redis broken


@pytest.mark.parametrize(
    "error", [redis.ConnectionError("down"), redis.TimeoutError("timed out"), OSError("reset")]
)
def test_broken_redis_gives_degraded_200_never_5xx(
    small_world: SmallWorld, payload: dict, error: Exception
) -> None:
    broken = BrokenRedis(error)
    with make_client(small_world.cfg, broken) as client:
        responses = [
            client.post("/score", json={**payload, "transaction_id": payload["transaction_id"] + n})
            for n in range(10)
        ]
        assert [r.status_code for r in responses] == [200] * 10
        assert all(r.json()["degraded"] is True for r in responses)
        assert all(r.json()["cached"] is False for r in responses)
        assert client.get("/healthz").status_code == 200
        ready = client.get("/readyz")
        assert ready.status_code == 200
        assert ready.json()["redis"] == "down"
    # The first failure opens the circuit: the other nine requests never touch Redis. The only
    # other call is the readiness PING, which ignores the circuit.
    assert broken.calls == 1 + 1


def test_degraded_score_uses_the_fallback_features(small_world: SmallWorld, payload: dict) -> None:
    request = ScoreRequest.model_validate(payload)
    scorer = Scorer.load(small_world.cfg)
    fallback = scorer.score(request, {})  # no history: count 0, ratio 1.0
    with make_client(small_world.cfg, BrokenRedis(redis.ConnectionError("down"))) as client:
        body = client.post("/score", json=payload).json()
    assert body["score"] == fallback.score
    features = compute_features(request.to_frame(), {})
    assert features["txn_count_24h"].iloc[0] == 0
    assert features["amt_ratio_to_card_mean"].iloc[0] == 1.0


def test_degraded_answers_are_not_cached_and_recovery_is_automatic(
    small_world: SmallWorld, fake_redis: Any, payload: dict
) -> None:
    clock = FakeClock()
    guard = RedisGuard(timeout_s=1.0, cooldown_s=1.0, clock=clock)
    flaky = FlakyRedis(fake_redis)
    with make_client(small_world.cfg, flaky, guard) as client:
        flaky.broken = True
        down = client.post("/score", json=payload).json()
        flaky.broken = False
        during_cooldown = client.post("/score", json=payload).json()  # circuit still open
        clock.now += 1.5  # the cooldown is over: the next request is the trial
        first = client.post("/score", json=payload).json()
        second = client.post("/score", json=payload).json()
        ready = client.get("/readyz").json()
    assert down["degraded"] is True
    assert during_cooldown["degraded"] is True
    assert (first["degraded"], first["cached"]) == (False, False)  # nothing degraded was cached
    assert (second["degraded"], second["cached"]) == (False, True)
    assert ready["redis"] == "up"


def test_circuit_skips_redis_during_cooldown_then_tries_once() -> None:
    clock = FakeClock()
    guard = RedisGuard(timeout_s=1.0, cooldown_s=2.0, clock=clock)
    attempts = []

    def failing() -> str:
        attempts.append(clock.now)
        raise redis.ConnectionError("down")

    def working() -> str:
        attempts.append(clock.now)
        return "ok"

    assert guard.run("op", failing, "fallback") == ("fallback", False)
    assert guard.circuit_open
    for _ in range(5):  # skipped without calling anything
        assert guard.run("op", working, "fallback") == ("fallback", False)
    assert len(attempts) == 1
    clock.now += 2.1
    assert not guard.circuit_open
    assert guard.run("op", failing, "fallback") == ("fallback", False)  # trial fails: open again
    assert guard.circuit_open and len(attempts) == 2
    clock.now += 2.1
    assert guard.run("op", working, "fallback") == ("ok", True)  # trial works: closed
    assert not guard.circuit_open
    assert guard.run("op", working, "fallback") == ("ok", True)
    guard.close()


def test_other_errors_are_not_swallowed() -> None:
    guard = RedisGuard(timeout_s=1.0)

    def buggy() -> None:
        raise ZeroDivisionError("bug")

    with pytest.raises(ZeroDivisionError):
        guard.run("op", buggy, None)
    assert not guard.circuit_open
    guard.close()


def test_degraded_with_cache_disabled(small_world: SmallWorld, payload: dict) -> None:
    cfg = small_world.cfg.model_copy(update={"cache_enabled": False})
    with make_client(cfg, BrokenRedis(redis.ConnectionError("down"))) as client:
        response = client.post("/score", json=payload)
    assert response.status_code == 200
    assert response.json()["degraded"] is True  # history still needs Redis


def test_counters_record_hits_misses_and_degraded(
    small_world: SmallWorld, fake_redis: Any, payload: dict
) -> None:
    flaky = FlakyRedis(fake_redis)
    with make_client(small_world.cfg, flaky) as client:
        client.post("/score", json=payload)  # miss
        client.post("/score", json=payload)  # hit
        client.post("/score", json=payload)  # hit
        flaky.broken = True
        client.post("/score", json={**payload, "transaction_id": 1})  # degraded (cache miss)
        counters = client.app.state.service.metrics.snapshot()
    assert counters["scored_requests"] == 4
    assert counters["cache_hits"] == 2
    assert counters["cache_misses"] == 2
    assert counters["degraded_requests"] == 1


# Redis slow or unreachable (real sockets, real client)


def test_unreachable_redis_is_fast_and_degraded(small_world: SmallWorld, payload: dict) -> None:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]  # nothing listens here once the probe closes
    cfg = small_world.cfg.model_copy(update={"redis_url": f"redis://127.0.0.1:{port}/0"})
    with TestClient(create_app(cfg, redis_client=make_redis_client(cfg))) as client:
        started = time.perf_counter()
        response = client.post("/score", json=payload)
        elapsed = time.perf_counter() - started
        ready = client.get("/readyz")
    assert response.status_code == 200 and response.json()["degraded"] is True
    assert elapsed < (cfg.redis_timeout_ms + cfg.inference_timeout_ms) / 1000
    assert ready.status_code == 200 and ready.json()["redis"] == "down"


def test_hung_redis_costs_one_timeout_then_the_circuit_skips_it(
    small_world: SmallWorld, payload: dict, silent_server: int
) -> None:
    cfg = small_world.cfg.model_copy(update={"redis_url": f"redis://127.0.0.1:{silent_server}/0"})
    budget = (cfg.redis_timeout_ms + cfg.inference_timeout_ms) / 1000
    timeout = cfg.redis_timeout_ms / 1000
    with TestClient(create_app(cfg, redis_client=make_redis_client(cfg))) as client:
        client.post("/score", json={**payload, "transaction_id": 1})  # warm-up: model, imports
        reset_circuit(client.app.state.service.redis_guard)
        started = time.perf_counter()
        first = client.post("/score", json={**payload, "transaction_id": 2})
        first_elapsed = time.perf_counter() - started
        rest = []
        for n in range(5):
            started = time.perf_counter()
            response = client.post("/score", json={**payload, "transaction_id": 10 + n})
            rest.append(time.perf_counter() - started)
            assert response.status_code == 200 and response.json()["degraded"] is True
        ready_started = time.perf_counter()
        ready = client.get("/readyz")
        ready_elapsed = time.perf_counter() - ready_started
    assert first.status_code == 200 and first.json()["degraded"] is True
    assert timeout * 0.9 <= first_elapsed < budget, first_elapsed
    assert max(rest) < timeout, rest  # the circuit is open: nobody waits for Redis
    assert ready.status_code == 200 and ready.json()["redis"] == "down"
    assert ready_elapsed < budget


def test_redis_that_blocks_for_seconds_cannot_delay_a_response(
    small_world: SmallWorld, payload: dict
) -> None:
    """Name resolution is not covered by socket timeouts (about 4 s in Docker when the Redis
    container is stopped); the guard's deadline is."""
    cfg = small_world.cfg
    budget = (cfg.redis_timeout_ms + cfg.inference_timeout_ms) / 1000
    guard = RedisGuard.from_config(cfg)
    with make_client(cfg, SlowRedis(delay=2.0), guard) as client:
        client.post("/score", json=payload)  # warm-up
        reset_circuit(guard)
        started = time.perf_counter()
        response = client.post("/score", json={**payload, "transaction_id": 77})
        elapsed = time.perf_counter() - started
        assert response.status_code == 200 and response.json()["degraded"] is True
        ready_started = time.perf_counter()
        ready = client.get("/readyz")
        ready_elapsed = time.perf_counter() - ready_started
    assert elapsed < budget, elapsed
    assert ready.json()["redis"] == "down" and ready_elapsed < budget
