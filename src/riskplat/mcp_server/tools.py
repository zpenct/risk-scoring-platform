"""The four analyst tools as plain Python (no MCP imports, so they can be tested directly).

Every tool returns a JSON-serializable ``dict``. A failure returns
``{"error": {"code": ..., "message": ..., ...}}`` instead of raising, so an agent can read the
reason and correct the call; stack traces never leave this module (they go to the log).

Read-only guarantee: the warehouse is opened with ``read_only=True`` (DuckDB read-only mode, so
it cannot create or change the file), models are only loaded, and nothing is written to disk or
to Redis. ``score_transaction`` works in-process and does not use Redis, so it has no card
history (see ``HISTORY_NOTE``).
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from datetime import date
from typing import Any

import duckdb
from pydantic import ValidationError

from riskplat.calendar import date_for_day_index
from riskplat.config import Config, ConfigError, load_config
from riskplat.models.registry import (
    MODEL_FILE,
    RegistryError,
    get_current,
    list_versions,
    read_metadata,
)
from riskplat.serving.schemas import ScoreRequest
from riskplat.serving.scorer import ModelUnavailableError, Scorer
from riskplat.warehouse import Warehouse, WarehouseError, get_warehouse
from riskplat.warehouse.base import DRIFT_DAILY, PREDICTIONS_DAILY

logger = logging.getLogger(__name__)

DEFAULT_TOP_N = 10
MAX_TOP_N = 100
TOOL_NAMES = (
    "score_transaction",
    "get_model_metrics",
    "get_drift_summary",
    "list_risky_transactions",
)
HISTORY_NOTE = (
    "Scored without card history (no Redis): txn_count_24h is 0 and amt_ratio_to_card_mean is "
    "1.0, so the score can differ from the one the live API or the batch run gives for the "
    "same transaction."
)
SIMULATED_NOTE = (
    "SIMULATED DRIFT: this day's transactions were changed on purpose by "
    "riskplat.drift.simulate to test detection. The drift is not real."
)
STATUSES = ("ok", "warn", "critical")


class ToolFailure(Exception):
    """A problem with the tool's input or data that the caller can act on."""

    def __init__(self, code: str, message: str, **details: Any) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details

    def to_dict(self) -> dict[str, Any]:
        return {"error": {"code": self.code, "message": self.message, **self.details}}


def is_error(result: dict[str, Any]) -> bool:
    """True for the structured error shape returned by every tool on failure."""
    return "error" in result


def parse_date(value: Any, name: str = "date") -> date:
    """``YYYY-MM-DD`` text to a date; anything else is an ``invalid_date`` failure."""
    if not isinstance(value, str):
        raise ToolFailure("invalid_date", f"{name} must be a string like 2018-04-30")
    try:
        return date.fromisoformat(value.strip())
    except ValueError:
        raise ToolFailure(
            "invalid_date", f"{name} {value!r} is not a valid date; use YYYY-MM-DD"
        ) from None


def _to_date(value: Any) -> date:
    """A date from a query result cell (``datetime.date``, ``Timestamp`` or ``datetime``)."""
    return value.date() if hasattr(value, "date") else value


class AnalystTools:
    """The four tools, bound to one configuration."""

    def __init__(self, cfg: Config | None = None, warehouse: Warehouse | None = None) -> None:
        self.cfg = load_config() if cfg is None else cfg
        self._warehouse = warehouse
        self._scorers: dict[tuple[str, int], Scorer] = {}

    # ----- plumbing

    @property
    def warehouse(self) -> Warehouse:
        if self._warehouse is None:
            self._warehouse = get_warehouse(self.cfg, read_only=True)
        return self._warehouse

    def _guard(self, tool: str, body: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        """Run a tool body; turn every failure into the structured error shape."""
        try:
            return body()
        except ToolFailure as exc:
            logger.info("mcp_tool_failed tool=%s code=%s", tool, exc.code)
            return exc.to_dict()
        except (WarehouseError, duckdb.Error, ConfigError) as exc:
            logger.warning("mcp_tool_unavailable tool=%s reason=%s", tool, exc)
            return ToolFailure(
                "warehouse_unavailable",
                f"The warehouse could not be read: {exc}",
                hint="Run `make backfill` (and `make drift`) first.",
            ).to_dict()
        except Exception:
            logger.exception("mcp_tool_crashed tool=%s", tool)
            return ToolFailure(
                "internal_error", f"{tool} failed unexpectedly; the details are in the server log"
            ).to_dict()

    def _query(self, sql: str, params: dict[str, Any] | None = None) -> Any:
        return self.warehouse.read_sql(sql, params)

    def _date_range(self, table: str) -> tuple[date, date] | None:
        frame = self._query(
            f"SELECT min(score_date) AS first_day, max(score_date) AS last_day FROM {table}"
        )
        first, last = frame.loc[0, "first_day"], frame.loc[0, "last_day"]
        if first is None or last is None or first != first:  # None or NaT
            return None
        return _to_date(first), _to_date(last)

    def _no_data(self, table: str, day: date | None) -> ToolFailure:
        available = self._date_range(table)
        where = f"for {day}" if day else "yet"
        if available is None:
            return ToolFailure(
                "no_data",
                f"{table} has no rows {where}.",
                hint="Run `make backfill` (and `make drift`) first.",
            )
        return ToolFailure(
            "no_data",
            f"{table} has no rows {where}. Available dates: {available[0]} to {available[1]}.",
            first_date=str(available[0]),
            last_date=str(available[1]),
        )

    def _scorer(self) -> Scorer:
        """Scorer of the current model; reloaded when the model file changes."""
        try:
            version = get_current(self.cfg.models_dir)
            stamp = (self.cfg.models_dir / version / MODEL_FILE).stat().st_mtime_ns
            key = (version, stamp)
            if key not in self._scorers:
                self._scorers = {key: Scorer.load(self.cfg, version)}
        except (RegistryError, ModelUnavailableError, OSError) as exc:
            raise ToolFailure(
                "model_unavailable", f"No model could be loaded: {exc}", hint="Run `make train`."
            ) from None
        return self._scorers[key]

    # ----- tools

    def score_transaction(self, transaction: dict[str, Any]) -> dict[str, Any]:
        """Score one raw transaction with the current model (no card history, no Redis)."""
        return self._guard("score_transaction", lambda: self._score_transaction(transaction))

    def _score_transaction(self, transaction: Any) -> dict[str, Any]:
        if not isinstance(transaction, dict):
            raise ToolFailure("invalid_transaction", "transaction must be an object of fields")
        try:
            request = ScoreRequest.model_validate(transaction)
        except ValidationError as exc:
            problems = [
                {"field": ".".join(str(p) for p in e["loc"]) or "(root)", "problem": e["msg"]}
                for e in exc.errors()
            ]
            raise ToolFailure(
                "invalid_transaction",
                f"The transaction is not valid ({len(problems)} problems).",
                problems=problems,
            ) from None
        scorer = self._scorer()
        result = scorer.score(request, {})
        return {
            "transaction_id": result.transaction_id,
            "score": result.score,
            "decision": result.decision,
            "model_version": result.model_version,
            "threshold": scorer.threshold,
            "model_data_source": scorer.data_source,
            "history_used": False,
            "note": HISTORY_NOTE,
        }

    def get_model_metrics(self, version: str | None = None) -> dict[str, Any]:
        """Metrics, threshold and data ranges of a model version (default: the current one)."""
        return self._guard("get_model_metrics", lambda: self._get_model_metrics(version))

    def _get_model_metrics(self, version: str | None) -> dict[str, Any]:
        models_dir = self.cfg.models_dir
        available = list_versions(models_dir)
        try:
            current: str | None = get_current(models_dir)
        except RegistryError:
            current = None
        name = version if version is not None else current
        if name is None:
            raise ToolFailure(
                "no_current_model",
                "No version was given and models/CURRENT is missing.",
                available_versions=available,
                hint="Run `make train`.",
            )
        try:
            meta = read_metadata(name, models_dir)
        except RegistryError:
            raise ToolFailure(
                "unknown_model",
                f"Model {name!r} does not exist. Available versions: {available}.",
                available_versions=available,
            ) from None
        start = self.cfg.start_date
        ranges = {}
        for split in ("train", "val", "test"):
            days = meta.get(f"{split}_days")
            if days:
                ranges[split] = {
                    "days": list(days),
                    "dates": [
                        str(date_for_day_index(days[0], start)),
                        str(date_for_day_index(days[1], start)),
                    ],
                }
        return {
            "version": name,
            "is_current": name == current,
            "current_version": current,
            "available_versions": available,
            "model_type": meta.get("model_type"),
            "data_source": meta.get("data_source"),
            "trained_at": meta.get("trained_at"),
            "threshold": meta.get("threshold"),
            "threshold_selected_on": meta.get("threshold_selected_on"),
            "cost_ratio": meta.get("cost_ratio"),
            "n_features": len(meta.get("features", [])),
            "split_ranges": ranges,
            "metrics": meta.get("metrics", {}),
        }

    def get_drift_summary(self, date: str | None = None) -> dict[str, Any]:
        """PSI and status per feature for one scored day (default: the latest day)."""
        return self._guard("get_drift_summary", lambda: self._get_drift_summary(date))

    def _get_drift_summary(self, day_text: str | None) -> dict[str, Any]:
        table = DRIFT_DAILY.name
        if day_text is None:
            span = self._date_range(table)
            if span is None:
                raise self._no_data(table, None)
            day = span[1]
        else:
            day = parse_date(day_text)
        rows = self._query(
            f"SELECT feature, psi, status, simulated FROM {table} "
            "WHERE score_date = $day ORDER BY psi DESC, feature",
            {"day": day},
        )
        if rows.empty:
            raise self._no_data(table, day)
        counts = {name: int((rows["status"] == name).sum()) for name in STATUSES}
        worst = next(name for name in reversed(STATUSES) if counts[name] > 0)
        simulated = bool(rows["simulated"].any())
        out: dict[str, Any] = {
            "date": str(day),
            "latest_date_used": day_text is None,
            "simulated": simulated,
            "worst_status": worst,
            "counts": counts,
            "thresholds": {
                "warn": self.cfg.drift.warn_threshold,
                "critical": self.cfg.drift.critical_threshold,
            },
            "features": [
                {"feature": r.feature, "psi": round(float(r.psi), 6), "status": r.status}
                for r in rows.itertuples()
            ],
        }
        if simulated:
            out["note"] = SIMULATED_NOTE
        return out

    def list_risky_transactions(self, date: str, top_n: int = DEFAULT_TOP_N) -> dict[str, Any]:
        """The ``top_n`` highest-scoring transactions of one scored day (``top_n`` at most 100)."""
        return self._guard("list_risky_transactions", lambda: self._list_risky(date, top_n))

    def _list_risky(self, day_text: Any, top_n: Any) -> dict[str, Any]:
        day = parse_date(day_text)
        if isinstance(top_n, bool) or not isinstance(top_n, int) or top_n < 1:
            raise ToolFailure(
                "invalid_top_n", f"top_n must be a whole number from 1 to {MAX_TOP_N}"
            )
        applied = min(top_n, MAX_TOP_N)
        table = PREDICTIONS_DAILY.name
        totals = self._query(
            "SELECT count(*) AS n, "
            "sum(CASE WHEN decision = 'block' THEN 1 ELSE 0 END) AS blocked "
            f"FROM {table} WHERE score_date = $day",
            {"day": day},
        )
        total = int(totals.loc[0, "n"])
        if total == 0:
            raise self._no_data(table, day)
        rows = self._query(
            "SELECT TransactionID, score, decision, model_version, threshold "
            f"FROM {table} WHERE score_date = $day "
            "ORDER BY score DESC, TransactionID LIMIT $n",
            {"day": day, "n": applied},
        )
        out: dict[str, Any] = {
            "date": str(day),
            "top_n_requested": top_n,
            "top_n_applied": applied,
            "total_scored": total,
            "total_blocked": int(totals.loc[0, "blocked"]),
            "transactions": [
                {
                    "transaction_id": int(r.TransactionID),
                    "score": round(float(r.score), 6),
                    "decision": r.decision,
                    "model_version": r.model_version,
                    "threshold": round(float(r.threshold), 6),
                }
                for r in rows.itertuples()
            ],
        }
        if applied < top_n:
            out["note"] = f"top_n was capped at {MAX_TOP_N}."
        return out
