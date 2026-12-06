"""Request payloads and the repeat pattern of the load test.

``build_payloads`` takes a random (seeded) sample of validation-period rows of the configured
data source (synthetic or real) and turns them into ``POST /score`` bodies. ``TrafficSource``
hands them out one by one; with probability ``repeat_ratio`` it instead repeats one of the most
recent bodies unchanged, which is what makes the response cache useful.

Not thread safe. Locust runs users as gevent greenlets that never switch inside ``next``.
"""

from __future__ import annotations

import json
import random
from collections import deque
from pathlib import Path
from typing import Any

from riskplat.calendar import SECONDS_PER_DAY
from riskplat.config import Config
from riskplat.data import schema
from riskplat.data.ingest import load_transactions
from riskplat.serving.schemas import payload_from_row

DEFAULT_REPEAT_RATIO = 0.3
DEFAULT_RECENT_SIZE = 200  # repeats are drawn from this many most recent new requests
DEFAULT_POOL_SIZE = 20_000
DEFAULT_SEED = 42


def build_payloads(
    cfg: Config, n: int = DEFAULT_POOL_SIZE, seed: int = DEFAULT_SEED
) -> list[dict[str, Any]]:
    """Up to ``n`` request bodies from random validation-period rows (each row at most once)."""
    raw = load_transactions(cfg)
    day = raw[schema.TIME_COLUMN] // SECONDS_PER_DAY
    validation = raw[(day >= cfg.splits.val_start) & (day <= cfg.splits.val_end)]
    if validation.empty:
        raise ValueError("No validation-period rows in the data source")
    sample = validation.sample(n=min(n, len(validation)), random_state=seed)
    return [payload_from_row(row) for _, row in sample.iterrows()]


def write_payloads(payloads: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for body in payloads:
            handle.write(json.dumps(body, separators=(",", ":")) + "\n")


def read_payloads(path: Path | str) -> list[dict[str, Any]]:
    with Path(path).open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def read_payload_lines(path: Path | str) -> list[str]:
    """The request bodies as ready-to-send JSON text. Text is not tracked by the garbage
    collector, unlike 20,000 dictionaries, so the load generator itself pauses less."""
    with Path(path).open(encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip()]


class TrafficSource[Body]:
    """Endless stream of ``(body, is_repeat)``. A body is whatever the pool holds (dicts or
    JSON text)."""

    def __init__(
        self,
        payloads: list[Body],
        repeat_ratio: float = DEFAULT_REPEAT_RATIO,
        recent_size: int = DEFAULT_RECENT_SIZE,
        seed: int = DEFAULT_SEED,
    ) -> None:
        if not payloads:
            raise ValueError("payloads is empty")
        if not 0.0 <= repeat_ratio < 1.0:
            raise ValueError(f"repeat_ratio must be in [0, 1), got {repeat_ratio}")
        self._payloads = payloads
        self._repeat_ratio = repeat_ratio
        self._recent: deque[Body] = deque(maxlen=recent_size)
        self._rng = random.Random(seed)
        self._cursor = 0

    @property
    def new_requests(self) -> int:
        """How many distinct bodies were handed out (more than the pool size means it wrapped)."""
        return self._cursor

    @property
    def wrapped(self) -> bool:
        """True once a body was reused as a "new" request because the pool ran out."""
        return self._cursor > len(self._payloads)

    def next(self) -> tuple[Body, bool]:
        if self._recent and self._rng.random() < self._repeat_ratio:
            return self._rng.choice(self._recent), True
        body = self._payloads[self._cursor % len(self._payloads)]
        self._cursor += 1
        self._recent.append(body)
        return body, False
