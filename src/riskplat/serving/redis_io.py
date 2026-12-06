"""Redis client factory and the protection around every Redis call of the API.

``RedisGuard`` (one per process) runs each Redis call in a small thread pool and waits at most
``REDIS_TIMEOUT_MS`` for it. The socket timeout of the client alone is not enough: name
resolution is not covered by it. In Docker Compose, resolving the host ``redis`` while that
container is stopped takes about 4 seconds, which would stall every request.

After a failure the guard also opens a circuit: for ``REDIS_COOLDOWN_SECONDS`` calls are skipped
at once (no waiting). The first call after the cooldown is a trial; if it works, Redis is used
again. This keeps latency low and the pool free while Redis is down.

``RequestState`` is the per-request view: the first failing Redis call marks the request as
degraded and the remaining Redis calls of that request are skipped.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, TypeVar

import redis
from redis.backoff import NoBackoff
from redis.retry import Retry

from riskplat.config import Config

logger = logging.getLogger(__name__)

T = TypeVar("T")
MILLISECONDS_PER_SECOND = 1000
# After a Redis failure, skip Redis for this long before trying again.
REDIS_COOLDOWN_SECONDS = 1.0
# Threads that run Redis calls. A call stuck in name resolution occupies one until it returns.
REDIS_WORKERS = 32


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


class RedisGuard:
    """Deadline and circuit breaker shared by all requests."""

    def __init__(
        self,
        timeout_s: float,
        *,
        cooldown_s: float = REDIS_COOLDOWN_SECONDS,
        workers: int = REDIS_WORKERS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.timeout_s = timeout_s
        self.cooldown_s = cooldown_s
        self._clock = clock
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="redis")
        self._lock = threading.Lock()
        self._tripped = False
        self._skip_until = 0.0

    @classmethod
    def from_config(cls, cfg: Config) -> RedisGuard:
        return cls(cfg.redis_timeout_ms / MILLISECONDS_PER_SECOND)

    def close(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)

    @property
    def circuit_open(self) -> bool:
        with self._lock:
            return self._clock() < self._skip_until

    def run(
        self,
        operation: str,
        call: Callable[[], T],
        fallback: T,
        *,
        respect_circuit: bool = True,
    ) -> tuple[T, bool]:
        """Run ``call`` with the deadline. Returns ``(value, True)`` or ``(fallback, False)``.

        Only Redis, network and timeout errors are absorbed; programming errors still raise.
        ``respect_circuit=False`` (used by the readiness probe) calls Redis even while the circuit
        is open.
        """
        with self._lock:
            now = self._clock()
            if respect_circuit and now < self._skip_until:
                return fallback, False
            if respect_circuit and self._tripped:
                # Cooldown is over: this call is the trial. Others skip until it finishes.
                self._skip_until = now + self.cooldown_s
        try:
            value = self._pool.submit(call).result(timeout=self.timeout_s)
        except (redis.RedisError, OSError) as exc:  # includes the deadline (TimeoutError)
            reason = str(exc) or "no answer within the deadline"
            logger.warning(
                "redis_degraded operation=%s error=%s reason=%r",
                operation,
                type(exc).__name__,
                reason,
            )
            with self._lock:
                if not self._tripped:
                    logger.warning("redis_circuit_open cooldown_s=%s", self.cooldown_s)
                self._tripped = True
                self._skip_until = self._clock() + self.cooldown_s
            return fallback, False
        with self._lock:
            if self._tripped:
                logger.info("redis_circuit_closed")
            self._tripped = False
            self._skip_until = 0.0
        return value, True


@dataclass
class RequestState:
    """What happened to Redis during one request."""

    redis: RedisGuard
    degraded: bool = False

    def guard(self, operation: str, call: Callable[[], T], fallback: T) -> T:
        """Run ``call`` through the shared guard. On a Redis problem return ``fallback`` and set
        ``degraded``; later calls of this request are skipped."""
        if self.degraded:
            return fallback
        value, ok = self.redis.run(operation, call, fallback)
        if not ok:
            self.degraded = True
        return value


def ping(client: Any, guard: RedisGuard) -> bool:
    """True if Redis answers ``PING`` inside the deadline. Never raises, ignores the circuit."""
    answered, ok = guard.run("ping", lambda: bool(client.ping()), False, respect_circuit=False)
    return ok and answered
