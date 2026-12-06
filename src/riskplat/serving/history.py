"""Per-card transaction history used for ``txn_count_24h`` and ``amt_ratio_to_card_mean``.

``history[card_uid]`` is a list of ``(timestamp, amount)`` events, the format that
``riskplat.features.compute_features`` takes in online mode. ``InMemoryHistory`` keeps the events
in process memory (one process, lost on restart); it is the store used when no Redis is wired in
and in tests.
"""

from __future__ import annotations

import threading
from collections import defaultdict
from typing import Protocol

from riskplat.features.build import MEAN_WINDOW_SECONDS

Events = list[tuple[float, float]]


class HistoryStore(Protocol):
    def get(self, card_uid: str, ts: float) -> Events:
        """Events of the card that can still affect a transaction at time ``ts``."""
        ...

    def append(self, card_uid: str, transaction_id: int, ts: float, amount: float) -> None:
        """Remember a scored transaction."""
        ...


class InMemoryHistory:
    """Thread-safe in-process history. A transaction id is stored once per card."""

    def __init__(self) -> None:
        self._events: dict[str, dict[int, tuple[float, float]]] = defaultdict(dict)
        self._lock = threading.Lock()

    def get(self, card_uid: str, ts: float) -> Events:
        with self._lock:
            events = list(self._events.get(card_uid, {}).values())
        oldest = ts - MEAN_WINDOW_SECONDS
        return sorted(e for e in events if e[0] >= oldest)

    def append(self, card_uid: str, transaction_id: int, ts: float, amount: float) -> None:
        with self._lock:
            self._events[card_uid][transaction_id] = (float(ts), float(amount))
