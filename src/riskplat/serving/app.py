"""FastAPI application. Run with ``make serve``.

Endpoints: ``POST /score``, ``GET /healthz``, ``GET /readyz``. Interactive docs are at ``/docs``.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from riskplat.config import Config, load_config
from riskplat.serving.cache import ScoreCache
from riskplat.serving.history import HistoryStore, RedisHistory
from riskplat.serving.redis_io import RedisGuard, make_redis_client
from riskplat.serving.schemas import ScoreRequest, ScoreResponse
from riskplat.serving.scorer import ModelUnavailableError, Scorer
from riskplat.serving.service import InferenceTimeoutError, ScoringService

logger = logging.getLogger(__name__)


def create_app(
    cfg: Config | None = None,
    *,
    scorer: Scorer | None = None,
    history: HistoryStore | None = None,
    redis_client: Any | None = None,
    redis_guard: RedisGuard | None = None,
) -> FastAPI:
    """Build the app. ``scorer``, ``history``, ``redis_client`` and ``redis_guard`` can be
    injected (tests). By default the model in ``models/CURRENT`` is loaded at startup and Redis
    is ``REDIS_URL``. If no model can be loaded the app still starts and answers 503 on
    ``/score`` and ``/readyz``.
    """
    config = cfg if cfg is not None else load_config()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        loaded = scorer
        if loaded is None:
            try:
                loaded = Scorer.load(config)
            except ModelUnavailableError as exc:
                logger.error("model_unavailable reason=%r", str(exc))
        client = redis_client if redis_client is not None else make_redis_client(config)
        cache = ScoreCache(
            client, enabled=config.cache_enabled, ttl_seconds=config.cache_ttl_seconds
        )
        service = ScoringService(
            config,
            loaded,
            history if history is not None else RedisHistory(client),
            cache,
            redis_client=client,
            redis_guard=redis_guard,
        )
        app.state.service = service
        try:
            yield
        finally:
            service.close()

    app = FastAPI(title="Risk Scoring API", version="0.1.0", lifespan=lifespan)

    @app.post(
        "/score",
        response_model=ScoreResponse,
        responses={503: {"description": "No model loaded, or inference over budget"}},
    )
    def score(payload: ScoreRequest, request: Request) -> ScoreResponse:
        service: ScoringService = request.app.state.service
        try:
            return service.score(payload)
        except ModelUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from None
        except InferenceTimeoutError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from None

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz(request: Request) -> JSONResponse:
        service: ScoringService = request.app.state.service
        if service.scorer is None:
            return JSONResponse(status_code=503, content={"status": "no_model"})
        # Redis is reported, never required: the API answers (degraded) without it.
        redis_up = service.redis_up()
        return JSONResponse(
            content={
                "status": "ready",
                "model_version": service.scorer.version,
                "data_source": service.scorer.data_source,
                "redis": None if redis_up is None else ("up" if redis_up else "down"),
            }
        )

    return app
