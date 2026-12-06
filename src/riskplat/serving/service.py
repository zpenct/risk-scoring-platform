"""Request handling: history, inference budget and response assembly.

``ScoringService.score`` is a plain blocking function. The API calls it from FastAPI's worker
threads (a sync endpoint), so the event loop is never blocked by pandas or LightGBM.

Inference runs in a separate pool and the caller waits at most ``INFERENCE_TIMEOUT_MS``. A model
call that overruns keeps its pool thread until it finishes (a running thread cannot be
cancelled), but the request is answered at once with ``InferenceTimeoutError``.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout

from riskplat.config import Config
from riskplat.serving.cache import CachedScore, ScoreCache, cache_key
from riskplat.serving.history import HistoryStore
from riskplat.serving.redis_io import RequestState
from riskplat.serving.schemas import ScoreRequest, ScoreResponse
from riskplat.serving.scorer import ModelUnavailableError, Scorer, ScoreResult

logger = logging.getLogger(__name__)

INFERENCE_WORKERS = os.cpu_count() or 1


class InferenceTimeoutError(Exception):
    """Raised when scoring did not finish inside the inference budget."""


class ScoringService:
    def __init__(
        self,
        cfg: Config,
        scorer: Scorer | None,
        history: HistoryStore,
        cache: ScoreCache,
    ) -> None:
        self.cfg = cfg
        self.scorer = scorer
        self.history = history
        self.cache = cache
        self._pool = ThreadPoolExecutor(
            max_workers=INFERENCE_WORKERS, thread_name_prefix="inference"
        )

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    def _infer(self, scorer: Scorer, request: ScoreRequest, card_uid: str) -> ScoreResult:
        events = self.history.get(card_uid, request.transaction_dt)
        future = self._pool.submit(scorer.score, request, {card_uid: events})
        try:
            return future.result(timeout=self.cfg.inference_timeout_ms / 1000)
        except FutureTimeout:
            future.cancel()
            raise InferenceTimeoutError(
                f"Scoring did not finish within {self.cfg.inference_timeout_ms} ms"
            ) from None

    def score(self, request: ScoreRequest) -> ScoreResponse:
        """Score one request. Raises ``ModelUnavailableError`` or ``InferenceTimeoutError``."""
        scorer = self.scorer
        if scorer is None:
            raise ModelUnavailableError("No model is loaded. Run `make train` and restart the API.")
        state = RequestState()
        key = cache_key(scorer.version, request)
        hit = self.cache.get(key, state)
        if hit is not None:
            return ScoreResponse(
                transaction_id=request.transaction_id,
                score=hit.score,
                decision=hit.decision,  # type: ignore[arg-type]
                model_version=hit.model_version,
                cached=True,
                degraded=False,
            )
        card_uid = scorer.card_uid(request)
        result = self._infer(scorer, request, card_uid)
        self.history.append(
            card_uid, request.transaction_id, request.transaction_dt, request.transaction_amt
        )
        # A degraded answer used fallback features, so it must not be served again from the cache.
        if not state.degraded:
            self.cache.set(
                key, CachedScore(result.score, result.decision, result.model_version), state
            )
        return ScoreResponse(
            transaction_id=result.transaction_id,
            score=result.score,
            decision=result.decision,  # type: ignore[arg-type]
            model_version=result.model_version,
            cached=False,
            degraded=state.degraded,
        )
