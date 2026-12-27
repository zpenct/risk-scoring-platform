"""Scoring playground: the real scoring API, run in process against an in-memory Redis.

The dashboard sends requests to ``riskplat.serving.app.create_app`` through FastAPI's test
client, so the answer (score, decision, ``cached``, ``degraded``) comes from the same code as
``make serve``. Redis is ``fakeredis``: the cache and the card history live in this process only
and never touch a real Redis. "Redis down" makes every Redis call fail, like stopping the
container in the load test.

The history store is wrapped to remember which earlier events of the card the API used, and the
derived features are then computed from those events with ``riskplat.features`` (display only;
the score itself comes from the API).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from riskplat.config import Config
from riskplat.features import compute_features
from riskplat.features.build import DERIVED_FEATURES
from riskplat.serving.history import Events, RedisHistory
from riskplat.serving.redis_io import RedisGuard, RequestState
from riskplat.serving.schemas import ScoreRequest
from riskplat.serving.scorer import Scorer

logger = logging.getLogger(__name__)

REDIS_DOWN_MESSAGE = "Redis is down (dashboard switch)"
# Shorter than the API default (1 s) so the page recovers at once after "Redis down" is cleared.
REDIS_COOLDOWN_S = 0.0


class SwitchableRedis:
    """Delegates to ``inner`` unless ``down`` is set; then every call raises."""

    def __init__(self, inner: Any, error: type[Exception]) -> None:
        self.inner = inner
        self.error = error
        self.down = False

    def __getattr__(self, name: str) -> Any:
        if self.down:

            def fail(*args: Any, **kwargs: Any) -> Any:
                raise self.error(REDIS_DOWN_MESSAGE)

            return fail
        return getattr(self.inner, name)


class RecordingHistory:
    """``RedisHistory`` that remembers the events returned by the last ``get``."""

    def __init__(self, inner: RedisHistory) -> None:
        self.inner = inner
        self.last_events: Events = []

    def get(self, card_uid: str, ts: float, state: RequestState) -> Events:
        events = self.inner.get(card_uid, ts, state)
        self.last_events = list(events)
        return events

    def append(
        self, card_uid: str, transaction_id: int, ts: float, amount: float, state: RequestState
    ) -> None:
        self.inner.append(card_uid, transaction_id, ts, amount, state)


@dataclass
class PlaygroundResult:
    status_code: int
    response: dict[str, Any]
    features: dict[str, float] | None
    history_events: int


class Playground:
    """One in-process API with its own in-memory Redis. Call ``close`` when done."""

    def __init__(self, cfg: Config) -> None:
        import fakeredis
        import redis
        from fastapi.testclient import TestClient

        from riskplat.serving.app import create_app

        self.cfg = cfg
        self.redis = SwitchableRedis(
            fakeredis.FakeRedis(server=fakeredis.FakeServer(), decode_responses=True),
            redis.ConnectionError,
        )
        self.history = RecordingHistory(RedisHistory(self.redis))
        guard = RedisGuard(cfg.redis_timeout_ms / 1000, cooldown_s=REDIS_COOLDOWN_S)
        app = create_app(
            cfg.model_copy(update={"cache_enabled": True}),
            redis_client=self.redis,
            redis_guard=guard,
            history=self.history,
        )
        self._client = TestClient(app)
        self._client.__enter__()  # runs the app's startup: loads the model, warms it up
        # The guard logs a warning on every failed Redis call; with the switch on that is the
        # point, not a problem.
        logging.getLogger("riskplat.serving.redis_io").setLevel(logging.ERROR)

    def close(self) -> None:
        self._client.__exit__(None, None, None)

    def set_redis_down(self, down: bool) -> None:
        self.redis.down = down

    def ready(self) -> dict[str, Any]:
        return self._client.get("/readyz").json()

    def metrics(self) -> dict[str, Any]:
        return self._client.get("/metrics-lite").json()

    def score(self, body: dict[str, Any]) -> PlaygroundResult:
        """POST ``body`` to ``/score``. Invalid input gives the API's 422 answer."""
        self.history.last_events = []
        response = self._client.post("/score", json=body)
        payload = response.json()
        if response.status_code != 200:
            return PlaygroundResult(response.status_code, payload, None, 0)
        if payload.get("cached"):
            # A cache hit is answered before the history is read: no features to show.
            return PlaygroundResult(200, payload, None, 0)
        events = self.history.last_events
        return PlaygroundResult(200, payload, self._derived_features(body, events), len(events))

    @staticmethod
    def _derived_features(body: dict[str, Any], events: Events) -> dict[str, float]:
        """The three derived features for ``body`` given the card events the API used."""
        request = ScoreRequest.model_validate(body)
        history = {Scorer.card_uid(request): events}
        frame = compute_features(request.to_frame(), history)
        return {name: float(frame.iloc[0][name]) for name in DERIVED_FEATURES}
