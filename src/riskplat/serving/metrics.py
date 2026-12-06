"""In-process counters and latency percentiles for ``GET /metrics-lite``.

Thread-safe. Everything is reset when the process restarts. Latencies are kept for the last
``LATENCY_WINDOW`` requests only (a rolling window), so percentiles describe recent traffic.
"""

from __future__ import annotations

import threading
from collections import Counter, deque
from typing import Any

import numpy as np

LATENCY_WINDOW = 10_000
PERCENTILES = (50, 95, 99)


class Metrics:
    """Counters of ``POST /score``.

    ``requests_total`` counts every request to ``/score`` (including rejected ones) and
    ``errors_by_status`` the non-2xx ones by HTTP status. ``scored_requests`` counts requests
    that produced a score. ``cache_hit_rate`` is hits / (hits + misses) over requests that
    consulted the cache, and ``None`` before the first lookup (or when the cache is disabled).
    """

    def __init__(self, latency_window: int = LATENCY_WINDOW) -> None:
        self._lock = threading.Lock()
        self._latency_window = latency_window
        self._latencies: deque[float] = deque(maxlen=latency_window)
        self._requests = 0
        self._errors: Counter[int] = Counter()
        self._scored = 0
        self._cache_hits = 0
        self._cache_misses = 0
        self._degraded = 0
        self._by_version: dict[str, dict[str, int]] = {}
        self._shadow_logged = 0
        self._shadow_failed = 0
        self._shadow_dropped = 0

    def record_request(self, status: int, latency_ms: float) -> None:
        """One finished HTTP request to ``/score``."""
        with self._lock:
            self._requests += 1
            self._latencies.append(latency_ms)
            if not 200 <= status < 300:
                self._errors[status] += 1

    def record_scored(
        self,
        *,
        cache_lookup: bool,
        cached: bool,
        degraded: bool,
        model_version: str | None = None,
        blocked: bool = False,
    ) -> None:
        """One request that produced a score."""
        with self._lock:
            self._scored += 1
            if cache_lookup:
                if cached:
                    self._cache_hits += 1
                else:
                    self._cache_misses += 1
            if degraded:
                self._degraded += 1
            if model_version is not None:
                per_version = self._by_version.setdefault(
                    model_version, {"scored": 0, "blocked": 0, "degraded": 0}
                )
                per_version["scored"] += 1
                per_version["blocked"] += int(blocked)
                per_version["degraded"] += int(degraded)

    def record_shadow(self, *, logged: bool) -> None:
        """One shadow comparison finished (``logged``) or could not be written."""
        with self._lock:
            if logged:
                self._shadow_logged += 1
            else:
                self._shadow_failed += 1

    def record_shadow_dropped(self) -> None:
        """A shadow comparison was skipped because too many were waiting."""
        with self._lock:
            self._shadow_dropped += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            lookups = self._cache_hits + self._cache_misses
            latencies = np.array(self._latencies, dtype="float64")
            latency: dict[str, Any] = {"window_requests": int(latencies.size)}
            for percentile in PERCENTILES:
                value = float(np.percentile(latencies, percentile)) if latencies.size else None
                latency[f"p{percentile}"] = value
            latency["max"] = float(latencies.max()) if latencies.size else None
            return {
                "requests_total": self._requests,
                "scored_requests": self._scored,
                "errors_by_status": {str(k): v for k, v in sorted(self._errors.items())},
                "cache_hits": self._cache_hits,
                "cache_misses": self._cache_misses,
                "cache_hit_rate": self._cache_hits / lookups if lookups else None,
                "degraded_requests": self._degraded,
                "latency_ms": latency,
                "latency_window": self._latency_window,
                "by_model_version": {k: dict(v) for k, v in sorted(self._by_version.items())},
                "shadow": {
                    "logged": self._shadow_logged,
                    "failed": self._shadow_failed,
                    "dropped": self._shadow_dropped,
                },
            }
