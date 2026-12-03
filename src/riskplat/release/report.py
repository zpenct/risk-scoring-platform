"""Markdown release report: one page per candidate-versus-champion validation."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

from riskplat.config import Config

if TYPE_CHECKING:
    from riskplat.release.gate import GateResult

REPORT_DIR = "releases"


def report_path(result: GateResult, cfg: Config) -> Path:
    champion = result.champion or "none"
    return cfg.reports_dir / REPORT_DIR / f"{result.candidate}-vs-{champion}.md"


def _cell(text: object) -> str:
    return str(text).replace("|", "/").replace("\r", " ").replace("\n", " ")


def _number(value: object, digits: int = 4) -> str:
    return f"{value:.{digits}f}" if isinstance(value, int | float) else "n/a"


def _metrics_table(result: GateResult) -> list[str]:
    models = result.summary.get("models", {})
    lines = [
        "| model | split | PR-AUC | recall @ precision 90% | expected cost | threshold |",
        "|---|---|---|---|---|---|",
    ]
    for version in (result.candidate, result.champion):
        info = models.get(version) if version else None
        if not info or "metrics" not in info:
            if version:
                note = info.get("error", "not available") if info else "not available"
                lines.append(f"| {version} | n/a | {_cell(note)} | | | |")
            continue
        for split in ("val", "test"):
            m = info["metrics"][split]
            cost = m.get("expected_cost")
            lines.append(
                f"| {version} | {split} | {_number(m['pr_auc'])} "
                f"| {_number(m['recall_at_precision_90'], 3)} "
                f"| {_number(cost, 1)} | {_number(info.get('threshold'))} |"
            )
    return lines


def render_report(result: GateResult) -> str:
    s = result.summary
    verdict = "PASS" if result.passed else "FAIL"
    champion = result.champion or "none (first release)"
    lines = [
        f"# Release report: {result.candidate} vs {champion}",
        "",
        f"**Verdict: {verdict}**",
        f"({len(result.failed_blockers)} failed blocker(s), {len(result.warnings)} warning(s), "
        f"{sum(c.skipped for c in result.checks)} skipped)",
        "",
        "## Checks",
        "",
        "| check | status | severity | details |",
        "|---|---|---|---|",
    ]
    for c in result.checks:
        lines.append(f"| {_cell(c.name)} | {c.status} | {c.severity} | {_cell(c.details)} |")

    lines += ["", "## Metrics", "", *_metrics_table(result)]
    lines += [
        "",
        "Metrics are recomputed from the stored models on the data source named below. "
        "Expected cost is the total on the split: false negatives x cost ratio + false "
        "positives x 1, each model at its own stored threshold.",
        "",
        "## Context",
        "",
        f"- Cost ratio (FN:FP): {s.get('cost_ratio')}:1",
        f"- Data source: {s.get('data_source')}",
    ]
    for version, info in s.get("models", {}).items():
        if info.get("trained_data_source") is not None:
            lines.append(f"- {version} was trained on: {info['trained_data_source']} data")
    lines += [
        f"- Git commit: {s.get('git_sha')}",
        f"- Generated at: {datetime.now(UTC).isoformat(timespec='seconds')}",
        "",
        "## Assumptions",
        "",
        f"- The cost ratio {s.get('cost_ratio')}:1 is an assumption, not business data (D15).",
        f"- Dates are synthetic: day 0 maps to {s.get('start_date')} (D3, D24). "
        "The dataset has no real calendar.",
        "- The time split is by day_index: train 0-119, validation 120-149, test 150-181 (D12).",
    ]
    if s.get("data_source") == "synthetic":
        lines.append("- The data is synthetic; these numbers say nothing about real fraud.")
    return "\n".join(lines) + "\n"


def write_gate_report(result: GateResult, cfg: Config) -> Path:
    """Write the report (overwriting an earlier one for the same pair) and return its path."""
    path = report_path(result, cfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_report(result), encoding="utf-8")
    return path
