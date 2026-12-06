"""Request handling: routing, cache, history, inference budget and response assembly.

``ScoringService.score`` is a plain blocking function. The API calls it from FastAPI's worker
threads (a sync endpoint), so the event loop is never blocked by pandas, LightGBM or Redis.

Routing: the ``Rollout`` object holds the stable model and, in shadow or canary mode, a
challenger. A request is routed by its card id (``Route``). The cache key contains the version of
the model that answers, so a canary answer is never served as a stable one.

Redis problems never fail a request: the first failing Redis call marks the request degraded
(``RequestState``), the remaining Redis calls of that request are skipped, features fall back to
``txn_count_24h = 0`` and ``amt_ratio_to_card_mean = 1.0``, and the answer is not cached.

Inference runs in a separate pool and the caller waits at most ``INFERENCE_TIMEOUT_MS``. A model
call that overruns keeps its pool thread until it finishes (a running thread cannot be
cancelled), but the request is answered at once with ``InferenceTimeoutError``.

Shadow scoring happens after the answer is ready and never waits for the caller: the challenger
scores the same transaction on the same worker and the pair of scores goes to the shadow log. An
error there is logged and counted and cannot change the response. A cached answer is not
shadow-scored (the model did not run for it).
"""

from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from typing import Any

from riskplat.config import Config
from riskplat.serving.cache import CachedScore, ScoreCache, cache_key
from riskplat.serving.history import Events, HistoryStore
from riskplat.serving.metrics import Metrics
from riskplat.serving.redis_io import RedisGuard, RequestState, ping
from riskplat.serving.rollout import Rollout
from riskplat.serving.schemas import ScoreRequest, ScoreResponse
from riskplat.serving.scorer import DECISION_BLOCK, ModelUnavailableError, Scorer, ScoreResult

logger = logging.getLogger(__name__)

# One worker on purpose. Scoring is pandas and NumPy code that holds the GIL; measured in the
# container, one thread scored 72 requests per second, two 62, four 30 and twenty 30 (docs/
# DECISIONS.md D29). More threads only add contention, so requests queue for the one worker.
INFERENCE_WORKERS = 1
# Shadow comparisons wait in the same queue as requests. Beyond this many waiting, new ones are
# dropped (and counted) so a slow challenger cannot build an unbounded backlog.
SHADOW_MAX_PENDING = 50
MILLISECONDS_PER_SECOND = 1000


class InferenceTimeoutError(Exception):
    """Raised when scoring did not finish inside the inference budget."""


class ScoringService:
    def __init__(
        self,
        cfg: Config,
        scorer: Scorer | None,
        history: HistoryStore,
        cache: ScoreCache,
        *,
        redis_client: Any | None = None,
        redis_guard: RedisGuard | None = None,
        metrics: Metrics | None = None,
        rollout: Rollout | None = None,
    ) -> None:
        self.cfg = cfg
        # Without a ``rollout`` the given scorer (if any) is the only model and is never replaced.
        self.rollout = rollout if rollout is not None else Rollout(cfg, pinned=scorer)
        self.history = history
        self.cache = cache
        self.redis_client = redis_client
        self.redis_guard = redis_guard if redis_guard is not None else RedisGuard.from_config(cfg)
        self.metrics = metrics if metrics is not None else Metrics()
        self._pool = ThreadPoolExecutor(
            max_workers=INFERENCE_WORKERS, thread_name_prefix="inference"
        )
        self._shadow_pending = 0
        self._shadow_lock = threading.Lock()

    @property
    def scorer(self) -> Scorer | None:
        """The stable model right now (``None`` if no model is loaded)."""
        state = self.rollout.state
        return None if state is None else state.stable

    def close(self) -> None:
        self.rollout.close()
        self._pool.shutdown(wait=False, cancel_futures=True)
        self.redis_guard.close()

    def redis_up(self) -> bool | None:
        """``True``/``False`` from a ``PING`` (bounded by the Redis timeout); ``None`` if the
        service has no Redis client."""
        return None if self.redis_client is None else ping(self.redis_client, self.redis_guard)

    def _run(self, deadline: float, function: Any, *args: Any) -> Any:
        """Run ``function`` on the inference worker and wait until ``deadline`` (monotonic)."""
        future = self._pool.submit(function, *args)
        try:
            return future.result(timeout=max(0.0, deadline - time.monotonic()))
        except FutureTimeout:
            future.cancel()  # work that has not started is dropped; a running call finishes
            raise InferenceTimeoutError(
                f"Scoring did not finish within {self.cfg.inference_timeout_ms} ms"
            ) from None

    def _infer(
        self, scorer: Scorer, request: ScoreRequest, card_uid: str, state: RequestState
    ) -> tuple[ScoreResult, Events]:
        """History lookup and model call, inside one inference budget (the budget also covers
        the time the call waits in the queue)."""
        deadline = time.monotonic() + self.cfg.inference_timeout_ms / MILLISECONDS_PER_SECOND
        events = self.history.get(card_uid, request.transaction_dt, state)
        result = self._run(deadline, scorer.score, request, {card_uid: events})
        return result, events

    def _submit_shadow(
        self,
        challenger: Scorer,
        answered: ScoreResult,
        request: ScoreRequest,
        card_uid: str,
        events: Events,
    ) -> None:
        """Queue a shadow comparison; never raises and never waits."""
        with self._shadow_lock:
            if self._shadow_pending >= SHADOW_MAX_PENDING:
                self.metrics.record_shadow_dropped()
                return
            self._shadow_pending += 1
        try:
            self._pool.submit(self._run_shadow, challenger, answered, request, card_uid, events)
        except RuntimeError:  # the pool is shut down (process is stopping)
            with self._shadow_lock:
                self._shadow_pending -= 1

    def _run_shadow(
        self,
        challenger: Scorer,
        answered: ScoreResult,
        request: ScoreRequest,
        card_uid: str,
        events: Events,
    ) -> None:
        try:
            shadow = challenger.score(request, {card_uid: events})
            logged = self.rollout.shadow_log.append(
                answered.transaction_id,
                answered.model_version,
                answered.score,
                shadow.model_version,
                shadow.score,
            )
            self.metrics.record_shadow(logged=logged)
        except Exception as exc:  # noqa: BLE001 - a shadow failure must not reach any request
            logger.warning(
                "shadow_scoring_failed transaction_id=%s reason=%r",
                answered.transaction_id,
                str(exc),
            )
            self.metrics.record_shadow(logged=False)
        finally:
            with self._shadow_lock:
                self._shadow_pending -= 1

    def score(self, request: ScoreRequest) -> ScoreResponse:
        """Score one request. Raises ``ModelUnavailableError`` or ``InferenceTimeoutError``."""
        rollout_state = self.rollout.state  # one read: the whole request sees one state
        if rollout_state is None:
            raise ModelUnavailableError("No model is loaded. Run `make train` and restart the API.")
        card_uid = Scorer.card_uid(request)
        route = rollout_state.route(card_uid)
        scorer = route.primary
        state = RequestState(self.redis_guard)
        key = cache_key(scorer.version, request)
        hit = self.cache.get(key, state)
        if hit is not None:
            self.metrics.record_scored(
                cache_lookup=self.cache.enabled,
                cached=True,
                degraded=False,
                model_version=hit.model_version,
                blocked=hit.decision == DECISION_BLOCK,
            )
            return ScoreResponse(
                transaction_id=request.transaction_id,
                score=hit.score,
                decision=hit.decision,  # type: ignore[arg-type]
                model_version=hit.model_version,
                cached=True,
                degraded=False,
            )
        result, events = self._infer(scorer, request, card_uid, state)
        self.history.append(
            card_uid, request.transaction_id, request.transaction_dt, request.transaction_amt, state
        )
        # A degraded answer used fallback features, so it must not be served again from the cache.
        if not state.degraded:
            self.cache.set(
                key, CachedScore(result.score, result.decision, result.model_version), state
            )
        if route.shadow is not None:
            self._submit_shadow(route.shadow, result, request, card_uid, events)
        self.metrics.record_scored(
            cache_lookup=self.cache.enabled,
            cached=False,
            degraded=state.degraded,
            model_version=result.model_version,
            blocked=result.decision == DECISION_BLOCK,
        )
        return ScoreResponse(
            transaction_id=result.transaction_id,
            score=result.score,
            decision=result.decision,  # type: ignore[arg-type]
            model_version=result.model_version,
            cached=False,
            degraded=state.degraded,
        )
