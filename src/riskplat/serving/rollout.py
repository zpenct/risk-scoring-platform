"""Rollout controls: stable model, optional challenger, shadow and canary, with hot reload.

Settings come from two places (docs/ARCHITECTURE.md section 8, decision D30):

* ``models/CURRENT`` names the **stable** version. ``rollout.stable`` in the config is only the
  fallback when ``CURRENT`` is missing or unreadable.
* The ``rollout`` block of the config gives ``challenger``, ``mode`` (``off``, ``shadow`` or
  ``canary``) and ``canary_percent``.

Modes:

* ``off``: every request is answered by the stable model; the challenger is not even loaded.
* ``shadow``: the stable model answers. The challenger scores the same transaction afterwards and
  both scores are appended to ``reports/shadow/shadow_log.jsonl``. The response never depends on
  the challenger, and a failure of the shadow path cannot fail a request.
* ``canary``: a card goes to the challenger when ``sha256(card_uid) % 100 < canary_percent``,
  otherwise to the stable model. The choice depends only on the card, so one card always meets
  the same model. The response carries the version that produced it.

``Rollout`` re-reads the config and ``CURRENT`` every ``reload_seconds`` on a background thread,
and on demand (``POST /admin/reload``). A reload loads and warms up what is missing, then swaps
the whole state in one assignment, so a request sees either the old or the new state, never a
mix. If the stable model cannot be loaded the old state stays. If only the challenger cannot be
loaded, the stable model is applied and the mode falls back to ``off``. Rolling back (mode
``off`` and/or ``CURRENT`` pointing at the previous version) needs no restart.

Only the ``rollout`` block and ``reload_seconds`` are re-read; other settings (Redis, cache,
timeouts, ``models`` directory) need a restart. Process environment variables cannot change while
the process runs, so a ``ROLLOUT_*`` variable in the process environment beats the file: roll back
by editing ``config/default.yaml`` (or remove the variable and restart).
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from riskplat.config import Config, ConfigError
from riskplat.models.registry import RegistryError, get_current
from riskplat.serving.scorer import ModelUnavailableError, Scorer

logger = logging.getLogger(__name__)

MODE_OFF = "off"
MODE_SHADOW = "shadow"
MODE_CANARY = "canary"
PERCENT_BUCKETS = 100
SHADOW_LOG_DIR = "shadow"
SHADOW_LOG_FILE = "shadow_log.jsonl"
RELOAD_THREAD_STOP_SECONDS = 2.0


def canary_bucket(card_uid: str) -> int:
    """Stable bucket 0-99 of a card: ``sha256(card_uid)`` read as a number, modulo 100."""
    digest = hashlib.sha256(card_uid.encode("utf-8")).digest()
    return int.from_bytes(digest, "big") % PERCENT_BUCKETS


@dataclass(frozen=True)
class Route:
    """The models that handle one request: ``primary`` answers, ``shadow`` only gets logged."""

    primary: Scorer
    shadow: Scorer | None = None


@dataclass(frozen=True)
class RolloutState:
    """One consistent set of models and settings. Replaced as a whole on reload."""

    stable: Scorer
    challenger: Scorer | None
    mode: str
    canary_percent: int
    note: str | None = None

    def choose_model(self, card_uid: str) -> str:
        """Version that answers a request of this card."""
        if (
            self.mode == MODE_CANARY
            and self.challenger is not None
            and canary_bucket(card_uid) < self.canary_percent
        ):
            return self.challenger.version
        return self.stable.version

    def route(self, card_uid: str) -> Route:
        if self.challenger is None or self.mode == MODE_OFF:
            return Route(self.stable)
        if self.mode == MODE_SHADOW:
            return Route(self.stable, self.challenger)
        chosen = self.choose_model(card_uid)
        return Route(self.challenger if chosen == self.challenger.version else self.stable)

    def describe(self) -> dict[str, Any]:
        """What ``GET /readyz`` shows about the rollout."""
        return {
            "mode": self.mode,
            "stable": self.stable.version,
            "challenger": self.challenger.version if self.challenger else None,
            "canary_percent": self.canary_percent if self.mode == MODE_CANARY else None,
            "note": self.note,
        }

    def key(self) -> tuple[Any, ...]:
        return (
            self.stable.version,
            self.challenger.version if self.challenger else None,
            self.mode,
            self.canary_percent,
        )


class ShadowLog:
    """Append-only JSON lines of shadow comparisons. Never raises: a full disk must not break
    scoring, so a failed write is logged and counted."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._lock = threading.Lock()
        self.written = 0
        self.failed = 0

    def append(
        self,
        transaction_id: int,
        stable_version: str,
        stable_score: float,
        challenger_version: str,
        challenger_score: float,
    ) -> bool:
        record = {
            "ts": datetime.now(UTC).isoformat(timespec="milliseconds"),
            "transaction_id": transaction_id,
            "stable_version": stable_version,
            "stable_score": stable_score,
            "challenger_version": challenger_version,
            "challenger_score": challenger_score,
        }
        line = json.dumps(record, separators=(",", ":")) + "\n"
        try:
            with self._lock:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(line)
                self.written += 1
        except OSError as exc:
            self.failed += 1
            logger.warning("shadow_log_write_failed path=%s reason=%r", self.path, str(exc))
            return False
        return True


def shadow_log_path(cfg: Config) -> Path:
    return cfg.reports_dir / SHADOW_LOG_DIR / SHADOW_LOG_FILE


Loader = Callable[[Config, str], Scorer]


def _load_and_warm(cfg: Config, version: str) -> Scorer:
    scorer = Scorer.load(cfg, version)
    scorer.warm_up()
    return scorer


class Rollout:
    """Holds the current ``RolloutState`` and keeps it up to date.

    Args:
        cfg: configuration at start-up (supplies ``models`` directory and the first settings).
        config_loader: called on each reload to get fresh settings. ``None`` re-reads nothing
            from files: the start-up ``rollout`` block stays, and only ``models/CURRENT`` is
            re-read.
        loader: ``(cfg, version) -> Scorer``; replaced in tests.
        pinned: a scorer that is used as the stable model for the whole life of the object. No
            reload happens (used when a caller injects a scorer).
    """

    def __init__(
        self,
        cfg: Config,
        *,
        config_loader: Callable[[], Config] | None = None,
        loader: Loader = _load_and_warm,
        shadow_log: ShadowLog | None = None,
        pinned: Scorer | None = None,
    ) -> None:
        self._cfg = cfg
        self._config_loader = config_loader if config_loader is not None else (lambda: cfg)
        self._loader = loader
        self.shadow_log = shadow_log if shadow_log is not None else ShadowLog(shadow_log_path(cfg))
        self._pinned = pinned
        self._state: RolloutState | None = (
            RolloutState(pinned, None, MODE_OFF, 0) if pinned is not None else None
        )
        self._reload_seconds = cfg.reload_seconds
        self._reload_lock = threading.Lock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.reloads = 0
        self.reload_failures = 0

    # State access

    @property
    def state(self) -> RolloutState | None:
        """The current state (``None`` while no model could be loaded). One read, no lock."""
        return self._state

    def choose_model(self, card_uid: str) -> str | None:
        state = self._state
        return None if state is None else state.choose_model(card_uid)

    # Reload

    def _desired(self, fresh: Config) -> tuple[str, str | None, str, int]:
        """``(stable, challenger, mode, canary_percent)`` from ``CURRENT`` and the config."""
        try:
            stable = get_current(self._cfg.models_dir)
        except RegistryError as exc:
            stable = fresh.rollout.stable
            logger.warning("rollout_current_unreadable fallback=%s reason=%r", stable, str(exc))
        rollout = fresh.rollout
        mode, challenger = rollout.mode, rollout.challenger
        if mode != MODE_OFF and (challenger is None or challenger == stable):
            logger.warning(
                "rollout_mode_ignored mode=%s challenger=%s stable=%s "
                "reason=needs a challenger different from the stable version",
                mode,
                challenger,
                stable,
            )
            mode = MODE_OFF
        return stable, challenger, mode, rollout.canary_percent

    def reload(self) -> bool:
        """Re-read config and ``CURRENT`` and swap the state if something changed.

        Returns ``True`` if the state changed. Never raises: problems are logged and the
        previous state stays.
        """
        if self._pinned is not None:
            return False
        with self._reload_lock:
            try:
                fresh = self._config_loader()
                stable_version, challenger_version, mode, percent = self._desired(fresh)
                old = self._state
                loaded = {}
                if old is not None:
                    loaded = {s.version: s for s in (old.stable, old.challenger) if s}
                stable = loaded.get(stable_version) or self._loader(self._cfg, stable_version)
            except (ConfigError, ModelUnavailableError, OSError, ValueError, KeyError) as exc:
                self.reload_failures += 1
                logger.error("rollout_reload_failed reason=%r keeping=%s", str(exc), self._brief())
                return False
            challenger, note = None, None
            if mode != MODE_OFF and challenger_version is not None:
                try:
                    challenger = loaded.get(challenger_version) or self._loader(
                        self._cfg, challenger_version
                    )
                except (ModelUnavailableError, OSError, ValueError, KeyError) as exc:
                    note = f"challenger {challenger_version} could not be loaded: {exc}"
                    mode = MODE_OFF
                    logger.error(
                        "rollout_challenger_unavailable version=%s reason=%r",
                        challenger_version,
                        str(exc),
                    )
            new = RolloutState(stable, challenger, mode, percent, note)
            self._reload_seconds = fresh.reload_seconds
            if old is not None and old.key() == new.key() and old.note == new.note:
                return False
            self._state = new  # one assignment: requests see the old or the new state
            self.reloads += 1
            logger.info(
                "rollout_reloaded stable=%s challenger=%s mode=%s canary_percent=%d previous=%s",
                new.stable.version,
                new.challenger.version if new.challenger else None,
                new.mode,
                new.canary_percent,
                None if old is None else old.key(),
            )
            if old is not None:
                self._collect_garbage()
            return True

    @staticmethod
    def _collect_garbage() -> None:
        """Drop models that are no longer used. The start-up objects were frozen out of the
        collector (gc.freeze in the app, decision D29), so unfreeze first, or a replaced model
        would never be freed. Costs one full collection (about 60 ms) per rollout change."""
        gc.unfreeze()
        gc.collect()
        gc.freeze()

    def _brief(self) -> str:
        state = self._state
        return "nothing" if state is None else f"{state.key()}"

    # Background thread

    def start(self) -> None:
        """Load the first state, then re-check every ``reload_seconds`` on a daemon thread."""
        self.reload()
        if self._pinned is not None or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._loop, name="rollout-reload", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while not self._stop.wait(self._reload_seconds):
            self.reload()

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(RELOAD_THREAD_STOP_SECONDS)
