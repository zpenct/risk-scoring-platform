"""Response cache: key rules, hit/miss behaviour, TTL, version isolation, disabled switch."""

from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

import pytest
from tests.conftest import SmallWorld

pytest.importorskip("fastapi")
pytest.importorskip("httpx2")

from fastapi.testclient import TestClient  # noqa: E402

from riskplat.config import Config  # noqa: E402
from riskplat.serving.app import create_app  # noqa: E402
from riskplat.serving.cache import (  # noqa: E402
    CachedScore,
    ScoreCache,
    cache_key,
    canonical_json,
)
from riskplat.serving.redis_io import RequestState  # noqa: E402
from riskplat.serving.schemas import ScoreRequest, payload_from_row  # noqa: E402
from riskplat.serving.scorer import Scorer  # noqa: E402


@pytest.fixture
def payload(small_world: SmallWorld) -> dict:
    return payload_from_row(small_world.raw.iloc[200])


class RecordingRedis:
    """Wraps a Redis client and records every command with its first argument."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner
        self.calls: list[tuple[str, Any]] = []

    def __getattr__(self, name: str) -> Callable[..., Any]:
        target = getattr(self._inner, name)

        def call(*args: Any, **kwargs: Any) -> Any:
            self.calls.append((name, args[0] if args else None))
            return target(*args, **kwargs)

        return call

    def score_calls(self) -> list[tuple[str, Any]]:
        return [c for c in self.calls if isinstance(c[1], str) and c[1].startswith("score:")]


def make_client(cfg: Config, redis_client: Any, scorer: Scorer | None = None) -> TestClient:
    return TestClient(create_app(cfg, scorer=scorer, redis_client=redis_client))


# Key rules


def test_canonical_json_ignores_key_order_and_number_spelling() -> None:
    assert canonical_json({"b": 1.0, "a": [2, {"y": 1, "x": 0.5}]}) == canonical_json(
        {"a": [2.0, {"x": 0.5, "y": 1}], "b": 1}
    )
    assert canonical_json({"v": -0.0}) == canonical_json({"v": 0})
    assert canonical_json({"v": 0.1}) != canonical_json({"v": 0.2})
    assert canonical_json({"s": "1"}) != canonical_json({"s": 1})
    assert canonical_json({"v": None}) != canonical_json({"v": 0})


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_canonical_json_rejects_non_finite_numbers(bad: float) -> None:
    with pytest.raises(ValueError, match="non-finite"):
        canonical_json({"v": bad})


def test_key_has_version_and_hash_and_depends_on_content(payload: dict) -> None:
    request = ScoreRequest.model_validate(payload)
    key = cache_key("v1", request)
    prefix, version, digest = key.split(":")
    assert (prefix, version) == ("score", "v1") and len(digest) == 64
    assert cache_key("v1", ScoreRequest.model_validate(payload)) == key
    assert cache_key("v2", request) != key
    changed = ScoreRequest.model_validate(
        {**payload, "transaction_amt": payload["transaction_amt"] + 1}
    )
    assert cache_key("v1", changed) != key


def test_omitted_and_null_optional_fields_share_a_key(payload: dict) -> None:
    with_null = ScoreRequest.model_validate({**payload, "d2": None})
    omitted = ScoreRequest.model_validate({k: v for k, v in payload.items() if k != "d2"})
    assert cache_key("v1", with_null) == cache_key("v1", omitted)


# Behaviour through the API


def test_second_identical_request_is_served_from_cache(
    small_world: SmallWorld, fake_redis: Any, payload: dict
) -> None:
    with make_client(small_world.cfg, fake_redis) as client:
        first = client.post("/score", json=payload).json()
        second = client.post("/score", json=payload).json()
    assert first["cached"] is False
    assert second["cached"] is True
    assert second["score"] == first["score"]
    assert {k: v for k, v in second.items() if k != "cached"} == {
        k: v for k, v in first.items() if k != "cached"
    }
    key = cache_key("v1", ScoreRequest.model_validate(payload))
    assert fake_redis.exists(key) == 1
    assert 0 < fake_redis.ttl(key) <= small_world.cfg.cache_ttl_seconds


def test_cache_hit_does_not_repeat_the_scoring(
    small_world: SmallWorld, fake_redis: Any, payload: dict, monkeypatch: pytest.MonkeyPatch
) -> None:
    scorer = Scorer.load(small_world.cfg)
    calls = []
    original = scorer.score
    monkeypatch.setattr(scorer, "score", lambda *a, **k: calls.append(1) or original(*a, **k))
    with make_client(small_world.cfg, fake_redis, scorer) as client:
        for _ in range(3):
            assert client.post("/score", json=payload).status_code == 200
    assert len(calls) == 1


def test_different_request_is_a_miss(
    small_world: SmallWorld, fake_redis: Any, payload: dict
) -> None:
    with make_client(small_world.cfg, fake_redis) as client:
        client.post("/score", json=payload)
        other = client.post("/score", json={**payload, "transaction_amt": 1234.5}).json()
    assert other["cached"] is False


def test_other_model_version_does_not_see_cached_scores(
    small_world: SmallWorld, fake_redis: Any, payload: dict
) -> None:
    cfg = small_world.cfg
    with make_client(cfg, fake_redis, Scorer.load(cfg, "v1")) as v1_client:
        v1 = v1_client.post("/score", json=payload).json()
        assert v1_client.post("/score", json=payload).json()["cached"] is True
    with make_client(cfg, fake_redis, Scorer.load(cfg, "v2")) as v2_client:
        v2 = v2_client.post("/score", json=payload).json()
        assert v2_client.post("/score", json=payload).json()["cached"] is True
    assert (v1["model_version"], v2["model_version"]) == ("v1", "v2")
    assert v2["cached"] is False
    assert v1["score"] != v2["score"]
    request = ScoreRequest.model_validate(payload)
    assert sorted(fake_redis.keys("score:*")) == sorted(
        [cache_key("v1", request), cache_key("v2", request)]
    )


def test_disabled_cache_never_touches_redis(
    small_world: SmallWorld, payload: dict, fake_redis: Any
) -> None:
    cfg = small_world.cfg.model_copy(update={"cache_enabled": False})
    recorder = RecordingRedis(fake_redis)
    with make_client(cfg, recorder) as client:
        first = client.post("/score", json=payload).json()
        second = client.post("/score", json=payload).json()
    assert first["cached"] is False and second["cached"] is False
    assert recorder.score_calls() == []
    assert fake_redis.keys("score:*") == []


def test_enabled_cache_reads_then_writes_score_key(
    small_world: SmallWorld, payload: dict, fake_redis: Any
) -> None:
    recorder = RecordingRedis(fake_redis)
    with make_client(small_world.cfg, recorder) as client:
        client.post("/score", json=payload)
    assert [name for name, _ in recorder.score_calls()] == ["get", "set"]


# Unit behaviour of ScoreCache


def test_unreadable_entry_is_a_miss_and_is_overwritten(fake_redis: Any, redis_guard: Any) -> None:
    cache = ScoreCache(fake_redis, enabled=True, ttl_seconds=60)
    state = RequestState(redis_guard)
    fake_redis.set("score:v1:abc", "not json")
    assert cache.get("score:v1:abc", state) is None
    fake_redis.set("score:v1:abc", json.dumps({"unexpected": 1}))
    assert cache.get("score:v1:abc", state) is None
    cache.set("score:v1:abc", CachedScore(0.25, "allow", "v1"), state)
    assert cache.get("score:v1:abc", state) == CachedScore(0.25, "allow", "v1")
    assert state.degraded is False


def test_entry_expires_after_ttl(fake_redis: Any, redis_guard: Any) -> None:
    cache = ScoreCache(fake_redis, enabled=True, ttl_seconds=5)
    cache.set("score:v1:k", CachedScore(0.5, "block", "v1"), RequestState(redis_guard))
    assert 0 < fake_redis.ttl("score:v1:k") <= 5
    fake_redis.expire("score:v1:k", 1)
    fake_redis.pexpire("score:v1:k", 1)
    time.sleep(0.05)
    assert cache.get("score:v1:k", RequestState(redis_guard)) is None
