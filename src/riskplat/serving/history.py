"""Per-card transaction history used for ``txn_count_24h`` and ``amt_ratio_to_card_mean``.

``get`` returns a list of ``(timestamp, amount)`` events, the format that
``riskplat.features.compute_features`` takes in online mode (``history[card_uid]``).

``RedisHistory`` keeps one sorted set per card, ``card:{card_uid}``: score = transaction time,
member = ``"{transaction_id}:{amount}"``. Memory per card is bounded by ``HISTORY_MAX_EVENTS``
(newest kept) and by a key expiry; reads only return the events that can still affect a
transaction (``MEAN_WINDOW_SECONDS`` back, strictly before it), so old or future-dated events
never change a feature. Decision D27 explains why events are not trimmed by their own timestamp.

``InMemoryHistory`` is the same thing in process memory (tests and Redis-free use).
"""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Any, Protocol

from riskplat.features.build import MEAN_WINDOW_SECONDS
from riskplat.serving.redis_io import RequestState

Events = list[tuple[float, float]]

KEY_PREFIX = "card"
# More than a card makes in 30 days in the real data except for a few outliers; for such a card
# the oldest events fall out and the online mean can differ from the batch mean (documented).
HISTORY_MAX_EVENTS = 2000
# Wall-clock lifetime of a card key without new transactions.
HISTORY_KEY_TTL_SECONDS = MEAN_WINDOW_SECONDS


class HistoryStore(Protocol):
    def get(self, card_uid: str, ts: float, state: RequestState) -> Events:
        """Events of the card that can still affect a transaction at time ``ts``."""
        ...

    def append(
        self, card_uid: str, transaction_id: int, ts: float, amount: float, state: RequestState
    ) -> None:
        """Remember a scored transaction."""
        ...


def card_key(card_uid: str) -> str:
    return f"{KEY_PREFIX}:{card_uid}"


def _member(transaction_id: int, amount: float) -> str:
    return f"{transaction_id}:{float(amount)!r}"


def _parse(member: str, ts: float) -> tuple[float, float]:
    return float(ts), float(member.rsplit(":", 1)[1])


class RedisHistory:
    """History in Redis. Every call goes through ``RequestState.guard``: on a Redis problem
    ``get`` returns no events (so the features take their fallback values) and ``append`` does
    nothing; the request is marked degraded."""

    def __init__(self, client: Any) -> None:
        self._client = client

    def get(self, card_uid: str, ts: float, state: RequestState) -> Events:
        key = card_key(card_uid)

        def read() -> Events:
            rows = self._client.zrangebyscore(
                key, ts - MEAN_WINDOW_SECONDS, f"({float(ts)!r}", withscores=True
            )
            return [_parse(member, score) for member, score in rows]

        return state.guard("history_get", read, [])

    def append(
        self, card_uid: str, transaction_id: int, ts: float, amount: float, state: RequestState
    ) -> None:
        key = card_key(card_uid)

        def write() -> None:
            pipe = self._client.pipeline(transaction=True)
            pipe.zadd(key, {_member(transaction_id, amount): float(ts)})
            pipe.zremrangebyrank(key, 0, -(HISTORY_MAX_EVENTS + 1))
            pipe.expire(key, HISTORY_KEY_TTL_SECONDS)
            pipe.execute()

        state.guard("history_append", write, None)


class InMemoryHistory:
    """Thread-safe in-process history. The same transaction is stored once per card."""

    def __init__(self) -> None:
        self._events: dict[str, dict[tuple[int, float], float]] = defaultdict(dict)
        self._lock = threading.Lock()

    def get(self, card_uid: str, ts: float, state: RequestState | None = None) -> Events:
        with self._lock:
            events = [(t, amt) for (_, amt), t in self._events.get(card_uid, {}).items()]
        oldest = ts - MEAN_WINDOW_SECONDS
        return sorted(e for e in events if oldest <= e[0] < ts)

    def append(
        self,
        card_uid: str,
        transaction_id: int,
        ts: float,
        amount: float,
        state: RequestState | None = None,
    ) -> None:
        with self._lock:
            self._events[card_uid][(transaction_id, float(amount))] = float(ts)
