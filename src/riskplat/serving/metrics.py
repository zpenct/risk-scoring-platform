"""In-process counters for ``GET /metrics-lite``. Thread-safe; reset when the process restarts."""

from __future__ import annotations

import threading
from typing import Any


class Metrics:
    """Counters of the scoring path.

    ``cache_hit_rate`` is hits / (hits + misses) over requests that consulted the cache, and
    ``None`` before the first lookup (or when the cache is disabled).
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._scored = 0
        self._cache_hits = 0
        self._cache_misses = 0
        self._degraded = 0

    def record_scored(self, *, cache_lookup: bool, cached: bool, degraded: bool) -> None:
        with self._lock:
            self._scored += 1
            if cache_lookup:
                if cached:
                    self._cache_hits += 1
                else:
                    self._cache_misses += 1
            if degraded:
                self._degraded += 1

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            lookups = self._cache_hits + self._cache_misses
            return {
                "scored_requests": self._scored,
                "cache_hits": self._cache_hits,
                "cache_misses": self._cache_misses,
                "cache_hit_rate": self._cache_hits / lookups if lookups else None,
                "degraded_requests": self._degraded,
            }
