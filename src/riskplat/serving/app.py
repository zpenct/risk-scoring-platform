"""FastAPI application. Run with ``make serve``.

Endpoints: ``POST /score``, ``GET /healthz``, ``GET /readyz``. Interactive docs are at ``/docs``.
"""

from __future__ import annotations

import gc
import ipaddress
import logging
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from starlette.responses import Response

from riskplat.config import Config, load_config
from riskplat.serving.cache import ScoreCache
from riskplat.serving.history import HistoryStore, RedisHistory
from riskplat.serving.redis_io import RedisGuard, make_redis_client
from riskplat.serving.rollout import Rollout
from riskplat.serving.schemas import ScoreRequest, ScoreResponse
from riskplat.serving.scorer import ModelUnavailableError, Scorer
from riskplat.serving.service import InferenceTimeoutError, ScoringService

logger = logging.getLogger(__name__)
request_logger = logging.getLogger("riskplat.serving.requests")
MILLISECONDS_PER_SECOND = 1000


def _log_request(request: Request, status: int, latency_ms: float) -> None:
    """One structured line per scored request. Only the transaction id identifies the request;
    the body (card fields, e-mail domains, amounts) is never logged."""
    scored: ScoreResponse | None = getattr(request.state, "score_response", None)
    request_logger.info(
        "score_request status=%d transaction_id=%s model_version=%s cached=%s degraded=%s "
        "latency_ms=%.1f",
        status,
        getattr(request.state, "transaction_id", None),
        scored.model_version if scored else None,
        scored.cached if scored else None,
        scored.degraded if scored else None,
        latency_ms,
    )


def _is_local(host: str) -> bool:
    """True for a loopback address (``127.0.0.1``, ``::1``, IPv4-mapped loopback)."""
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return address.is_loopback


def configure_logging() -> None:
    """Print INFO logs of this package when nothing else has set logging up (``make serve``,
    the container). Does nothing under pytest or when the host application has handlers."""
    root = logging.getLogger()
    if not root.handlers:
        logging.basicConfig(
            level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s"
        )


def create_app(
    cfg: Config | None = None,
    *,
    scorer: Scorer | None = None,
    history: HistoryStore | None = None,
    redis_client: Any | None = None,
    redis_guard: RedisGuard | None = None,
    rollout: Rollout | None = None,
    config_loader: Callable[[], Config] | None = None,
) -> FastAPI:
    """Build the app. ``scorer``, ``history``, ``redis_client``, ``redis_guard`` and ``rollout``
    can be injected (tests). By default the stable model named in ``models/CURRENT`` is loaded at
    startup and Redis is ``REDIS_URL``. If no model can be loaded the app still starts and
    answers 503 on ``/score`` and ``/readyz`` until a reload finds one.

    Hot reload (``riskplat.serving.rollout``): without an injected ``scorer`` or ``rollout`` the
    app re-reads ``models/CURRENT`` and the ``rollout`` settings every ``RELOAD_SECONDS`` and on
    ``POST /admin/reload``. The settings come from ``config_loader`` (``load_config`` when the
    app builds its own config; with an explicit ``cfg`` they stay as given unless a loader is
    passed). An injected ``scorer`` is pinned and never replaced.
    """
    configure_logging()
    config = cfg if cfg is not None else load_config()
    if config_loader is None and cfg is None:
        config_loader = load_config

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        active = rollout
        if active is None:
            if scorer is not None:
                scorer.warm_up()
                active = Rollout(config, pinned=scorer)
            else:
                active = Rollout(config, config_loader=config_loader)
        active.start()  # loads and warms up the first models, then starts the reload thread
        # A full garbage collection scans every object, and with the model loaded one took about
        # 64 ms in the container (measured), pausing all requests. Objects that exist now live
        # for the whole process, so keep them out of the scans (the next one then takes ~0 ms).
        gc.collect()
        gc.freeze()
        client = redis_client if redis_client is not None else make_redis_client(config)
        cache = ScoreCache(
            client, enabled=config.cache_enabled, ttl_seconds=config.cache_ttl_seconds
        )
        service = ScoringService(
            config,
            None,
            history if history is not None else RedisHistory(client),
            cache,
            redis_client=client,
            redis_guard=redis_guard,
            rollout=active,
        )
        app.state.service = service
        # Open the first Redis connection now, so the first request does not pay for it.
        service.redis_up()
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
        request.state.transaction_id = payload.transaction_id  # for the request log line
        try:
            response = service.score(payload)
        except ModelUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from None
        except InferenceTimeoutError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from None
        request.state.score_response = response
        return response

    @app.middleware("http")
    async def measure_and_log_score_requests(request: Request, call_next: Any) -> Response:
        """Latency, status counters and one log line per ``POST /score`` request."""
        if request.url.path != "/score" or request.method != "POST":
            return await call_next(request)
        started = time.perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            return response
        finally:
            latency_ms = (time.perf_counter() - started) * MILLISECONDS_PER_SECOND
            request.app.state.service.metrics.record_request(status, latency_ms)
            _log_request(request, status, latency_ms)

    @app.get("/metrics-lite")
    def metrics_lite(request: Request) -> dict[str, Any]:
        """Counters and latency percentiles of ``POST /score`` since the process started."""
        return request.app.state.service.metrics.snapshot()

    @app.post("/admin/reload")
    def admin_reload(request: Request) -> JSONResponse:
        """Re-read ``models/CURRENT`` and the rollout settings now. Localhost only."""
        host = request.client.host if request.client else ""
        if not _is_local(host):
            logger.warning("admin_reload_refused client=%s", host)
            return JSONResponse(
                status_code=403,
                content={"detail": "POST /admin/reload is allowed from localhost only"},
            )
        service: ScoringService = request.app.state.service
        changed = service.rollout.reload()
        state = service.rollout.state
        if state is None:
            return JSONResponse(status_code=503, content={"status": "no_model", "changed": changed})
        return JSONResponse(content={"status": "ok", "changed": changed, **state.describe()})

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    def readyz(request: Request) -> JSONResponse:
        service: ScoringService = request.app.state.service
        rollout_state = service.rollout.state  # one read, so the fields below agree
        if rollout_state is None:
            return JSONResponse(status_code=503, content={"status": "no_model"})
        # Redis is reported, never required: the API answers (degraded) without it.
        redis_up = service.redis_up()
        return JSONResponse(
            content={
                "status": "ready",
                "model_version": rollout_state.stable.version,
                "data_source": rollout_state.stable.data_source,
                "redis": None if redis_up is None else ("up" if redis_up else "down"),
                "rollout": rollout_state.describe(),
            }
        )

    return app
