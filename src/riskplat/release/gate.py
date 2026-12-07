"""Release gate framework: run checks on a candidate model, aggregate, write a report.

A check is a function ``check(ctx) -> Check``. A failed check with severity ``"blocker"`` fails
the gate (exit code 1); a failed ``"warning"`` is reported but does not. A check that raises is
recorded as a failed blocker, so a report is always written (decision D17).
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd

from riskplat.calendar import day_index_series, split_for_day_series
from riskplat.config import Config, ConfigError, load_config
from riskplat.data import schema
from riskplat.data.ingest import DataError, load_transactions
from riskplat.features import compute_features
from riskplat.models.evaluate import evaluate_scores
from riskplat.models.registry import ModelBundle, RegistryError, get_current, load_model
from riskplat.models.train import COST_FP, git_sha

logger = logging.getLogger(__name__)

Severity = Literal["blocker", "warning"]
FeatureFn = Callable[..., pd.DataFrame]


@dataclass(frozen=True)
class Check:
    """Outcome of one check. ``skipped`` means it did not apply (recorded, never a failure)."""

    name: str
    passed: bool
    details: str
    severity: Severity = "blocker"
    skipped: bool = False

    @property
    def status(self) -> str:
        if self.skipped:
            return "SKIP"
        if self.passed:
            return "PASS"
        return "FAIL" if self.severity == "blocker" else "WARN"


CheckFn = Callable[["GateContext"], Check]


@dataclass
class GateContext:
    """Everything a check may need. Heavy parts are computed once and cached."""

    cfg: Config
    candidate: str
    champion: str | None
    models_dir: Path
    raw: pd.DataFrame
    feature_fn: FeatureFn = compute_features
    _scores: dict[tuple[str, str], np.ndarray] = field(default_factory=dict, repr=False)

    @cached_property
    def candidate_bundle(self) -> ModelBundle:
        return load_model(self.candidate, self.models_dir)

    @cached_property
    def champion_bundle(self) -> ModelBundle | None:
        """The champion, or ``None`` when there is none or it is the candidate itself."""
        if self.champion is None or self.champion == self.candidate:
            return None
        return load_model(self.champion, self.models_dir)

    @cached_property
    def features(self) -> pd.DataFrame:
        """Batch-path features (``card_uid`` plus model features) of every raw row."""
        return self.feature_fn(self.raw)

    @cached_property
    def labels(self) -> pd.Series:
        return self.raw[schema.LABEL_COLUMN].astype("int64")

    @cached_property
    def split(self) -> pd.Series:
        return split_for_day_series(day_index_series(self.raw[schema.TIME_COLUMN]), self.cfg)

    def rows(self, split: str) -> pd.Series:
        """Boolean mask of the rows in ``split`` (``"train"``, ``"val"`` or ``"test"``)."""
        return self.split == split

    def scores(self, version: str, split: str) -> np.ndarray:
        """Scores of ``version`` on ``split`` (cached)."""
        key = (version, split)
        if key not in self._scores:
            bundle = self.bundle(version)
            self._scores[key] = bundle.score(self.features[self.rows(split)])
        return self._scores[key]

    def bundle(self, version: str) -> ModelBundle:
        if version == self.candidate:
            return self.candidate_bundle
        if self.champion_bundle is not None and version == self.champion:
            return self.champion_bundle
        raise KeyError(version)

    def metrics(self, version: str, split: str) -> dict[str, float | int]:
        """Metrics recomputed from the model, at the threshold stored in its metadata."""
        meta = self.bundle(version).metadata
        cost_fn = self.cfg.cost_ratio * COST_FP
        return evaluate_scores(
            self.labels[self.rows(split)],
            self.scores(version, split),
            meta.get("threshold"),
            cost_fn=cost_fn,
            cost_fp=COST_FP,
        )

    def prepare(self) -> None:
        """Load models and compute features now, so setup errors surface in one place."""
        _ = self.candidate_bundle, self.champion_bundle, self.features, self.split, self.labels


@dataclass
class GateResult:
    candidate: str
    champion: str | None
    checks: list[Check] = field(default_factory=list)
    summary: dict[str, Any] = field(default_factory=dict)
    report_path: Path | None = None

    @property
    def failed_blockers(self) -> list[Check]:
        return [
            c for c in self.checks if not c.passed and not c.skipped and c.severity == "blocker"
        ]

    @property
    def warnings(self) -> list[Check]:
        return [
            c for c in self.checks if not c.passed and not c.skipped and c.severity == "warning"
        ]

    @property
    def passed(self) -> bool:
        return not self.failed_blockers

    @property
    def exit_code(self) -> int:
        return 0 if self.passed else 1

    def to_dict(self) -> dict[str, Any]:
        """A JSON-safe copy, for passing the result between Airflow tasks."""
        return {
            "candidate": self.candidate,
            "champion": self.champion,
            "checks": [asdict(check) for check in self.checks],
            "summary": _plain(self.summary),
            "report_path": None if self.report_path is None else str(self.report_path),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GateResult:
        """Inverse of ``to_dict``."""
        report = data.get("report_path")
        return cls(
            candidate=data["candidate"],
            champion=data["champion"],
            checks=[Check(**check) for check in data["checks"]],
            summary=data["summary"],
            report_path=None if report is None else Path(report),
        )


def _plain(value: Any) -> Any:
    """Copy of ``value`` with NumPy numbers and paths turned into plain Python values."""
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def resolve_champion(value: str | None, models_dir: Path) -> str | None:
    """The version to compare with: ``value``, or ``models/CURRENT`` when it is empty.

    ``"none"`` (any case) means a first release with no champion. A missing ``CURRENT`` also
    gives ``None``.
    """
    if value is None or not value.strip():
        try:
            return get_current(models_dir)
        except RegistryError:
            return None
    return None if value.strip().lower() == "none" else value.strip()


def _check_name(fn: Callable[..., Any]) -> str:
    return getattr(fn, "__name__", "check").removeprefix("check_")


def _run_check(fn: CheckFn, ctx: GateContext) -> Check:
    try:
        return fn(ctx)
    except Exception as exc:  # a broken check must fail the gate, not crash it
        logger.exception("gate_check_raised check=%s", _check_name(fn))
        return Check(_check_name(fn), False, f"check raised {type(exc).__name__}: {exc}")


def _summarize(ctx: GateContext) -> dict[str, Any]:
    """Facts for the report. Best effort: a failure here must not hide the check results."""
    summary: dict[str, Any] = {
        "cost_ratio": ctx.cfg.cost_ratio,
        "data_source": ctx.cfg.data_source,
        "start_date": ctx.cfg.start_date.isoformat(),
        "git_sha": git_sha(ctx.cfg.root),
        "models": {},
    }
    for version in (ctx.candidate, ctx.champion):
        if version is None:
            continue
        try:
            ctx_bundle = ctx.bundle(version)
            summary["models"][version] = {
                "model_type": ctx_bundle.metadata.get("model_type"),
                "threshold": ctx_bundle.metadata.get("threshold"),
                "trained_data_source": ctx_bundle.metadata.get("data_source"),
                "metrics": {split: ctx.metrics(version, split) for split in ("val", "test")},
            }
        except Exception as exc:
            summary["models"][version] = {"error": f"{type(exc).__name__}: {exc}"}
    return summary


def run_gate(
    candidate: str,
    champion: str | None,
    cfg: Config,
    *,
    raw: pd.DataFrame | None = None,
    models_dir: Path | None = None,
    feature_fn: FeatureFn = compute_features,
    checks: list[CheckFn] | None = None,
    write_report: bool = True,
) -> GateResult:
    """Run the gate for ``candidate`` against ``champion`` (``None`` for a first release).

    ``raw`` defaults to the configured data source and ``models_dir`` to ``cfg.models_dir``.
    ``feature_fn`` is the batch feature function (tests inject a leaky one). Never raises for
    problems with the candidate or the data: they become failed checks. A report is written
    unless ``write_report`` is false.
    """
    from riskplat.release.checks import DEFAULT_CHECKS
    from riskplat.release.report import write_gate_report

    result = GateResult(candidate=candidate, champion=champion)
    models_dir = cfg.models_dir if models_dir is None else models_dir
    try:
        ctx = GateContext(
            cfg=cfg,
            candidate=candidate,
            champion=champion,
            models_dir=models_dir,
            raw=load_transactions(cfg) if raw is None else raw,
            feature_fn=feature_fn,
        )
        ctx.prepare()
    except (RegistryError, DataError, ConfigError, ValueError, KeyError) as exc:
        result.checks.append(Check("load_inputs", False, f"{type(exc).__name__}: {exc}"))
        result.summary = {
            "cost_ratio": cfg.cost_ratio,
            "data_source": cfg.data_source,
            "start_date": cfg.start_date.isoformat(),
            "git_sha": git_sha(cfg.root),
            "models": {},
        }
    else:
        for fn in DEFAULT_CHECKS if checks is None else checks:
            result.checks.append(_run_check(fn, ctx))
        result.summary = _summarize(ctx)

    if write_report:
        result.report_path = write_gate_report(result, cfg)
    for check in result.checks:
        logger.info(
            "gate_check name=%s status=%s details=%s", check.name, check.status, check.details
        )
    logger.info(
        "gate_result candidate=%s champion=%s verdict=%s blockers=%d warnings=%d report=%s",
        candidate,
        champion,
        "PASS" if result.passed else "FAIL",
        len(result.failed_blockers),
        len(result.warnings),
        result.report_path,
    )
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the release gate for a candidate model.")
    parser.add_argument("--candidate", default="v2", help="version to validate (default v2)")
    parser.add_argument(
        "--champion",
        default=None,
        help="version to compare with; default is models/CURRENT; 'none' for a first release",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")

    try:
        cfg = load_config()
    except ConfigError as exc:
        logger.error("gate_config_invalid reason=%s", exc)
        return 1
    champion = resolve_champion(args.champion, cfg.models_dir)
    return run_gate(args.candidate, champion, cfg).exit_code


if __name__ == "__main__":
    raise SystemExit(main())
