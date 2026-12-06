"""Redis client factory and the per-request degradation flag.

Every Redis call of the API goes through ``RequestState.guard``: on a timeout or connection
error it logs a warning, marks the request as degraded and returns a fallback. Later Redis
calls of the same request are skipped, so a hung Redis costs at most one timeout per request.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TypeVar

import redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from riskplat.config import Config

logger = logging.getLogger(__name__)

T = TypeVar("T")
MILLISECONDS_PER_SECOND = 1000


def make_redis_client(cfg: Config) -> redis.Redis:
    """Client with short socket timeouts (``REDIS_TIMEOUT_MS``) and no automatic retries.

    The connection is opened on first use, so building the client never fails.
    """
    timeout = cfg.redis_timeout_ms / MILLISECONDS_PER_SECOND
    return redis.Redis.from_url(
        cfg.redis_url,
        socket_timeout=timeout,
        socket_connect_timeout=timeout,
        retry=Retry(NoBackoff(), retries=0),
        decode_responses=True,
    )


@dataclass
class RequestState:
    """What happened to Redis during one request."""

    degraded: bool = False

    def guard(self, operation: str, call: Callable[[], T], fallback: T) -> T:
        """Run ``call``. On a Redis problem return ``fallback`` and set ``degraded``.

        ``operation`` names the call in the log line. Only Redis errors are caught; programming
        errors still raise.
        """
        if self.degraded:
            return fallback
        try:
            return call()
        except (redis.RedisError, OSError) as exc:
            self.degraded = True
            logger.warning(
                "redis_degraded operation=%s error=%s reason=%r",
                operation,
                type(exc).__name__,
                str(exc),
            )
            return fallback


def ping(client: Any) -> bool:
    """True if Redis answers ``PING``. Never raises."""
    try:
        return bool(client.ping())
    except (redis.RedisError, OSError):
        return False
