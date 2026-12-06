"""Redis response cache.

Key: ``score:{model_version}:{sha256(canonical request JSON)}``. The model version is part of
the key, so a new model never serves scores of an old one. Entries expire after
``CACHE_TTL_SECONDS``. With ``CACHE_ENABLED=false`` nothing is read or written.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass
from typing import Any

from riskplat.serving.redis_io import RequestState
from riskplat.serving.schemas import ScoreRequest

KEY_PREFIX = "score"


def _normalize(value: Any) -> Any:
    """Make equal values serialize equally: sorted dict keys come from ``json.dumps``; here
    ``1.0`` and ``1`` match, ``-0.0`` becomes ``0`` and nested containers are handled."""
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"Cannot cache a request with the non-finite value {value!r}")
        return int(value) if value.is_integer() else value
    if isinstance(value, dict):
        return {str(k): _normalize(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_normalize(v) for v in value]
    raise TypeError(f"Unsupported value in request: {type(value).__name__}")


def canonical_json(payload: dict[str, Any]) -> str:
    """Compact JSON with sorted keys and normalized numbers."""
    return json.dumps(_normalize(payload), sort_keys=True, separators=(",", ":"), allow_nan=False)


def cache_key(model_version: str, request: ScoreRequest) -> str:
    digest = hashlib.sha256(canonical_json(request.model_dump()).encode("utf-8")).hexdigest()
    return f"{KEY_PREFIX}:{model_version}:{digest}"


@dataclass(frozen=True)
class CachedScore:
    """What is stored for one request."""

    score: float
    decision: str
    model_version: str


class ScoreCache:
    def __init__(self, client: Any, *, enabled: bool, ttl_seconds: int) -> None:
        self._client = client
        self.enabled = enabled
        self.ttl_seconds = ttl_seconds

    def get(self, key: str, state: RequestState) -> CachedScore | None:
        """The cached score, or ``None`` on a miss, when disabled, or when Redis fails."""
        if not self.enabled:
            return None
        raw = state.guard("cache_get", lambda: self._client.get(key), None)
        if raw is None:
            return None
        try:
            return CachedScore(**json.loads(raw))
        except (ValueError, TypeError):
            return None  # an unreadable entry is a miss; the next set overwrites it

    def set(self, key: str, value: CachedScore, state: RequestState) -> None:
        if not self.enabled:
            return
        payload = json.dumps(asdict(value), separators=(",", ":"))
        state.guard("cache_set", lambda: self._client.set(key, payload, ex=self.ttl_seconds), None)
