"""Static results page (``make site``): one self-contained HTML file for GitHub Pages.

The page shows what the dashboard shows, frozen at the time it is built: model metrics, the
release gate report, the batch results, drift, the load test and the agent evaluation. Charts
are inline SVG (matplotlib), the reports are converted from Markdown, and nothing is loaded
from the network, so the file opens anywhere.

Every number comes from the same read-only sources as the dashboard (``riskplat.ui.data``) and
from the report files under ``reports/``. The page states the data source, the git commit and
the build time.

    python -m riskplat.ui.site                      # normal config -> site/index.html
    python -m riskplat.ui.site --demo               # the results of `make demo`
    python -m riskplat.ui.site --config FILE --out PATH
"""

from __future__ import annotations

import argparse
import base64
import html
import io
import logging
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from riskplat.config import PROJECT_ROOT, Config, ConfigError, load_config
from riskplat.mcp_server.tools import AnalystTools, is_error
from riskplat.ui import data

logger = logging.getLogger(__name__)

DEFAULT_OUT = PROJECT_ROOT / "site" / "index.html"
RESULTS_DOC = PROJECT_ROOT / "docs" / "RESULTS.md"
BIGQUERY_SECTION_START = "**Live BigQuery run**"
TOP_N = 10
STATUS_COLORS = {"ok": "#4c9f70", "warn": "#e0a030", "critical": "#d64545"}
STATUS_CODES = {"ok": 0, "warn": 1, "critical": 2}
VERSION_COLORS = {"v1": "#8da0cb", "v2": "#1f77b4"}
BLOCK_RATE_COLOR = "#d64545"
FIGURE_WIDTH_IN = 9.0
MARKDOWN_EXTENSIONS = ["tables", "fenced_code", "sane_lists"]
MODEL_COLUMNS = {
    "fraud_rate": "fraud rate",
    "pr_auc": "PR-AUC",
    "recall_at_precision_90": "recall at precision 0.9",
    "expected_cost": "expected cost",
    "false_negatives": "missed fraud",
    "false_positives": "false alarms",
}

# The four paths of the README architecture section, as plain boxes and arrows.
FLOWS: list[tuple[str, list[str]]] = [
    (
        "Batch (Airflow, one run per day; every task overwrites its date partition)",
        [
            "data",
            "build_features",
            "batch_predict",
            "publish_to_warehouse",
            "quality_check",
            "drift_monitor",
        ],
    ),
    (
        "Online (FastAPI; a Redis problem gives a degraded answer, never an error)",
        [
            "POST /score",
            "validate",
            "cache hit?",
            "card history (Redis)",
            "features + model",
            "answer",
        ],
    ),
    (
        "Release (the gate must pass first; rollback is one file)",
        ["train v2", "release gate + report", "shadow", "canary 10%", "CURRENT = v2"],
    ),
    (
        "Agent (read-only)",
        ["analyst question", "LLM agent", "MCP server, 4 read-only tools", "warehouse, models/"],
    ),
]

STYLE = """
:root { --fg:#1d2433; --muted:#5b6577; --line:#dde2ea; --card:#f6f8fb; --accent:#1f77b4; }
* { box-sizing: border-box; }
body { margin:0; font: 15px/1.55 system-ui, -apple-system, "Segoe UI", Roboto, sans-serif;
  color: var(--fg); background: #fff; }
header { padding: 40px 24px 24px; border-bottom: 1px solid var(--line);
  background: var(--card); }
main, header > div { max-width: 1040px; margin: 0 auto; }
main { padding: 8px 24px 64px; }
h1 { margin: 0 0 8px; font-size: 30px; }
h2 { margin: 48px 0 8px; font-size: 22px; border-bottom: 1px solid var(--line);
  padding-bottom: 6px; }
h3 { font-size: 17px; margin: 24px 0 6px; }
p.lead { font-size: 17px; max-width: 820px; }
.meta { color: var(--muted); font-size: 13px; }
.badges span { display:inline-block; margin: 4px 6px 0 0; padding: 2px 10px; border-radius: 12px;
  background:#e8eef7; font-size: 13px; }
.badges span.warn { background:#fdf0d5; }
nav a { margin-right: 14px; color: var(--accent); text-decoration: none; font-size: 14px; }
.cards { display:grid; grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); gap: 12px;
  margin: 20px 0; }
.card { border:1px solid var(--line); border-radius: 8px; padding: 12px 14px; background:#fff; }
.card b { display:block; font-size: 24px; }
.card span { color: var(--muted); font-size: 13px; }
.flow { display:flex; flex-wrap: wrap; align-items:center; gap: 6px; margin: 4px 0 14px; }
.flow span { border:1px solid var(--line); border-radius: 6px; padding: 3px 9px;
  background: var(--card); font-size: 13px; }
.flow i { color: var(--muted); font-style: normal; }
table { border-collapse: collapse; margin: 10px 0; font-size: 13.5px; }
th, td { border: 1px solid var(--line); padding: 4px 9px; text-align: left; vertical-align: top; }
th { background: var(--card); }
td.num { text-align: right; font-variant-numeric: tabular-nums; }
.figure { margin: 10px 0 4px; }
.figure svg, .figure img { width: 100%; height: auto; }
.figures { display:grid; grid-template-columns: repeat(auto-fit, minmax(320px, 1fr)); gap: 12px; }
.note { border-left: 4px solid #e0a030; background:#fdf7ea; padding: 8px 12px; margin: 12px 0; }
details { border:1px solid var(--line); border-radius: 8px; padding: 8px 14px; margin: 12px 0; }
details summary { cursor: pointer; font-weight: 600; }
.report, .scroll { overflow-x: auto; }
.report h1 { font-size: 20px; margin: 12px 0 6px; }
.report h2 { font-size: 17px; margin: 18px 0 6px; border: 0; }
code { background: var(--card); padding: 1px 4px; border-radius: 4px; font-size: 13px; }
pre { background: var(--card); padding: 10px; overflow-x: auto; }
footer { color: var(--muted); font-size: 13px; border-top:1px solid var(--line); margin-top: 48px;
  padding-top: 12px; }
"""


@dataclass
class SiteInputs:
    """Everything the page shows, collected once."""

    cfg: Config
    overview: data.Overview
    models: pd.DataFrame
    daily: pd.DataFrame
    drift: pd.DataFrame
    risky: dict | None
    reports: dict[str, Path | None]
    figures: list[Path]
    bigquery_markdown: str | None
    git_commit: str
    repo_url: str | None
    built_at: datetime


# ---------------------------------------------------------------------------------------------


def git_output(*args: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", *args], cwd=PROJECT_ROOT, capture_output=True, text=True, check=True
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip() or None


def commit_label() -> str:
    """Short commit id, marked when the working tree has uncommitted changes."""
    commit = git_output("rev-parse", "--short", "HEAD") or "unknown"
    dirty = git_output("status", "--porcelain", "--untracked-files=no")
    return f"{commit} (with uncommitted changes)" if dirty else commit


def repo_web_url(remote: str | None) -> str | None:
    """``https://github.com/o/r`` for an https or ssh GitHub remote, else ``None``."""
    if not remote:
        return None
    match = re.match(r"^(?:https://github\.com/|git@github\.com:)([^/]+/[^/]+?)(?:\.git)?$", remote)
    return f"https://github.com/{match.group(1)}" if match else None


def bigquery_section(path: Path = RESULTS_DOC) -> str | None:
    """The documented live BigQuery run (docs/RESULTS.md), up to the next heading."""
    if not path.is_file():
        return None
    text = path.read_text(encoding="utf-8")
    start = text.find(BIGQUERY_SECTION_START)
    if start < 0:
        return None
    end = text.find("\n## ", start)
    return text[start : end if end > 0 else len(text)].strip()


def collect(cfg: Config, repo_url: str | None = None) -> SiteInputs:
    tools: AnalystTools = data.open_tools(cfg)
    overview = data.overview(cfg, tools)
    risky = None
    if overview.last_day is not None:
        result = tools.list_risky_transactions(str(overview.last_day), TOP_N)
        risky = None if is_error(result) else result
    reports = {
        "release": data.latest_report(cfg, data.RELEASES_DIR),
        "drift": data.latest_report(cfg, "drift"),
        "loadtest": data.latest_report(cfg, "loadtest"),
        "agent": data.latest_report(cfg, data.AGENT_REPORTS_DIR),
    }
    figures = sorted((cfg.reports_dir / "figures").glob("threshold_*.png"))
    return SiteInputs(
        cfg=cfg,
        overview=overview,
        models=data.model_table(tools, overview.model_versions),
        daily=data.daily_totals(tools),
        drift=data.drift_rows(tools),
        risky=risky,
        reports=reports,
        figures=figures,
        bigquery_markdown=bigquery_section(),
        git_commit=commit_label(),
        repo_url=repo_url or repo_web_url(git_output("remote", "get-url", "origin")),
        built_at=datetime.now(UTC).replace(microsecond=0),
    )


# ---------------------------------------------------------------------------------------------
# Charts (inline SVG)


def _svg(figure, name: str) -> str:
    """SVG markup of a matplotlib figure. ``name`` salts the element ids so several charts can
    share one page, and keeps the output identical between builds."""
    import matplotlib

    buffer = io.StringIO()
    with matplotlib.rc_context({"svg.hashsalt": name, "svg.fonttype": "none"}):
        figure.savefig(buffer, format="svg", bbox_inches="tight", metadata={"Date": None})
    svg = buffer.getvalue()
    return svg[svg.index("<svg") :]


def _figure(height_in: float):
    from matplotlib.figure import Figure

    figure = Figure(figsize=(FIGURE_WIDTH_IN, height_in))
    axes = figure.subplots()
    axes.spines[["top", "right"]].set_visible(False)
    return figure, axes


def pr_auc_svg(models: pd.DataFrame) -> str:
    figure, axes = _figure(3.0)
    versions = list(dict.fromkeys(models["version"]))
    width = 0.8 / max(len(versions), 1)
    for i, version in enumerate(versions):
        rows = models[models["version"] == version].set_index("split").reindex(data.SPLITS)
        xs = [k + (i - (len(versions) - 1) / 2) * width for k in range(len(data.SPLITS))]
        bars = axes.bar(xs, rows["pr_auc"], width, label=version, color=VERSION_COLORS.get(version))
        axes.bar_label(bars, fmt="%.3f", fontsize=8)
    axes.set_xticks(range(len(data.SPLITS)), list(data.SPLITS))
    axes.set_ylabel("PR-AUC")
    axes.legend(frameon=False)
    return _svg(figure, "pr_auc")


def daily_svg(daily: pd.DataFrame) -> str:
    figure, axes = _figure(3.0)
    days = pd.to_datetime(daily["score_date"])
    axes.bar(days, daily["scored"], color="#c6d4e8", label="transactions scored")
    axes.set_ylabel("Transactions")
    rate = axes.twinx()
    rate.plot(days, daily["block_rate"] * 100, color=BLOCK_RATE_COLOR, marker="o", markersize=3)
    rate.set_ylabel("Blocked (%)", color=BLOCK_RATE_COLOR)
    rate.spines[["top"]].set_visible(False)
    figure.autofmt_xdate()
    return _svg(figure, "daily")


def drift_svg(drift: pd.DataFrame) -> str:
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch

    table = drift.pivot(index="feature", columns="score_date", values="status")
    codes = table.apply(lambda col: col.map(STATUS_CODES)).astype(float)
    figure, axes = _figure(0.32 * len(table) + 1.2)
    cmap = ListedColormap(list(STATUS_COLORS.values()))
    axes.imshow(codes.to_numpy(), aspect="auto", cmap=cmap, vmin=0, vmax=2, interpolation="nearest")
    axes.set_yticks(range(len(table)), list(table.index))
    days = list(table.columns)
    step = max(1, len(days) // 12)
    axes.set_xticks(
        range(0, len(days), step), [str(d) for d in days[::step]], rotation=45, ha="right"
    )
    simulated = sorted(drift.loc[drift["simulated"], "score_date"].unique())
    for day in simulated:
        x = days.index(day)
        axes.annotate("sim", (x, -0.6), ha="center", va="bottom", fontsize=7, annotation_clip=False)
    axes.legend(
        handles=[Patch(color=c, label=s) for s, c in STATUS_COLORS.items()],
        loc="upper left",
        bbox_to_anchor=(1.01, 1),
        frameon=False,
    )
    axes.spines[:].set_visible(False)
    return _svg(figure, "drift")


# ---------------------------------------------------------------------------------------------
# HTML pieces


def esc(value: object) -> str:
    return html.escape(str(value))


def markdown_html(text: str) -> str:
    import markdown

    return markdown.markdown(text, extensions=MARKDOWN_EXTENSIONS)


def report_html(path: Path | None, cfg: Config, title: str, open_: bool = False) -> str:
    if path is None:
        return ""
    shown = path.relative_to(cfg.root).as_posix() if path.is_relative_to(cfg.root) else path.name
    body = markdown_html(path.read_text(encoding="utf-8"))
    flag = " open" if open_ else ""
    return (
        f"<details{flag}><summary>{esc(title)} <span class='meta'>({esc(shown)})</span>"
        f"</summary><div class='report'>{body}</div></details>"
    )


def table_html(frame: pd.DataFrame, formats: dict[str, str]) -> str:
    head = "".join(f"<th>{esc(c)}</th>" for c in frame.columns)
    rows = []
    for record in frame.itertuples(index=False):
        cells = []
        for column, value in zip(frame.columns, record, strict=True):
            fmt = formats.get(column)
            if fmt and value is not None and not pd.isna(value):
                cells.append(f"<td class='num'>{esc(format(value, fmt))}</td>")
            else:
                cells.append(f"<td>{esc(value)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return (
        f"<div class='scroll'><table><thead><tr>{head}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def image_html(path: Path) -> str:
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")
    return (
        f"<div class='figure'><img alt='{esc(path.stem)}' src='data:image/png;base64,{encoded}'>"
        f"<div class='meta'>{esc(path.stem)}</div></div>"
    )


def card(value: str, label: str) -> str:
    return f"<div class='card'><b>{esc(value)}</b><span>{esc(label)}</span></div>"


SOURCE_LABELS = {"real": "real data (IEEE-CIS Kaggle files)", "synthetic": "synthetic data"}


def headline(inputs: SiteInputs) -> str:
    ov, models = inputs.overview, inputs.models
    cards = []
    if ov.has_batch_results:
        cards.append(
            card(f"{ov.rows_scored:,}", f"transactions scored in batch ({ov.days_scored} days)")
        )
        cards.append(card(f"{ov.rows_blocked / ov.rows_scored:.2%}", "of them blocked"))
    if not models.empty:
        test = models[models["split"] == "test"].set_index("version")
        if {"v1", "v2"} <= set(test.index):
            cards.append(
                card(
                    f"{test.loc['v2', 'pr_auc']:.3f} vs {test.loc['v1', 'pr_auc']:.3f}",
                    "test PR-AUC, v2 (LightGBM) vs v1 (logistic)",
                )
            )
            v1_cost, v2_cost = test.loc["v1", "expected_cost"], test.loc["v2", "expected_cost"]
            cards.append(
                card(f"{1 - v2_cost / v1_cost:.0%} lower", "expected cost on test, v2 against v1")
            )
    if ov.drift_days:
        cards.append(
            card(
                f"{ov.critical_days} of {ov.drift_days}",
                "days with a critical feature (PSI > 0.25)",
            )
        )
    return f"<div class='cards'>{''.join(cards)}</div>" if cards else ""


def flows_html() -> str:
    parts = []
    for title, steps in FLOWS:
        arrows = " <i>&rarr;</i> ".join(f"<span>{esc(s)}</span>" for s in steps)
        parts.append(f"<h3>{esc(title)}</h3><div class='flow'>{arrows}</div>")
    return "".join(parts)


def section_models(inputs: SiteInputs) -> str:
    models = inputs.models
    if models.empty:
        return "<p>No trained models.</p>"
    shown = models[models["split"] != "train"][
        [
            "version",
            "split",
            "rows",
            "fraud_rate",
            "pr_auc",
            "recall_at_precision_90",
            "threshold",
            "expected_cost",
            "false_negatives",
            "false_positives",
        ]
    ].rename(columns=MODEL_COLUMNS)
    train = models[models["split"] == "train"]
    train_text = ", ".join(f"{r.version} {r.pr_auc:.3f}" for r in train.itertuples())
    figures = "".join(image_html(p) for p in inputs.figures)
    ratio = models["cost_ratio"].iloc[0]
    return (
        "<p>Two models on the same features: <b>v1</b>, a logistic regression (the previous "
        "model), and <b>v2</b>, LightGBM (the candidate). Splits are by time: train on the "
        "earliest days, choose the threshold on validation, report on test once. PR-AUC is "
        "used because only about 3.5% of transactions are fraud. Expected cost counts a missed "
        f"fraud as {ratio:g} times a wrongly blocked transaction (an assumption, not business "
        "data).</p>"
        f"<div class='figure'>{pr_auc_svg(models)}</div>"
        + table_html(
            shown,
            {
                "rows": ",",
                "fraud rate": ".2%",
                "PR-AUC": ".3f",
                "recall at precision 0.9": ".3f",
                "threshold": ".4f",
                "expected cost": ",.0f",
                "missed fraud": ",",
                "false alarms": ",",
            },
        )
        + f"<p class='meta'>Train PR-AUC: {esc(train_text)}. The gap to validation shows that "
        "v2 overfits the training days; it was not tuned.</p>"
        + (
            f"<h3>Threshold choice on validation</h3><div class='figures'>{figures}</div>"
            if figures
            else ""
        )
        + report_html(
            inputs.reports["release"], inputs.cfg, "Release gate report: v2 against v1", open_=True
        )
    )


def section_batch(inputs: SiteInputs) -> str:
    daily, ov = inputs.daily, inputs.overview
    if daily.empty:
        return "<p>No batch results.</p>"
    risky = ""
    if inputs.risky:
        frame = pd.DataFrame(inputs.risky["transactions"])
        risky = (
            f"<h3>Highest scores on {esc(inputs.risky['date'])}</h3>"
            f"<p class='meta'>{inputs.risky['total_scored']:,} transactions scored that day, "
            f"{inputs.risky['total_blocked']:,} blocked.</p>"
            + table_html(frame, {"score": ".4f", "threshold": ".4f"})
        )
    return (
        "<p>The Airflow DAG <code>daily_scoring</code> builds the features of one day, scores "
        "them with the active model and overwrites that day's partition in the warehouse "
        f"(<b>{esc(inputs.cfg.warehouse_backend)}</b> for these numbers). Running a day twice "
        f"gives the same rows. Days {esc(ov.first_day)} to {esc(ov.last_day)}, model "
        f"{esc(ov.current_model)}.</p>"
        f"<div class='figure'>{daily_svg(daily)}</div>" + risky
    )


def section_drift(inputs: SiteInputs) -> str:
    drift, cfg = inputs.drift, inputs.cfg
    if drift.empty:
        return "<p>No drift results.</p>"
    critical = drift[drift["status"] == "critical"]
    days = []
    for day, rows in critical.groupby("score_date"):
        top = rows.sort_values("psi", ascending=False).iloc[0]
        label = " (simulated)" if rows["simulated"].any() else ""
        days.append(f"{day}{label}: {top.feature} {top.psi:.3f}")
    simulated = drift["simulated"].any()
    note = (
        "<div class='note'>Days marked <b>sim</b> carry <b>simulated drift</b>: their "
        "transactions were changed on purpose to test detection. That drift is not real.</div>"
        if simulated
        else "<div class='note'>No drift was simulated here. The critical days are natural "
        "shift in the data; their cause was not investigated.</div>"
    )
    listing = "".join(f"<li>{esc(d)}</li>" for d in days)
    return (
        "<p>Each scored day, the monitor compares every monitored feature and the score with "
        "the training data using PSI. Below "
        f"{cfg.drift.warn_threshold} is ok, up to {cfg.drift.critical_threshold} is warn, "
        "above is critical. Drift is a reason to look, not proof that the model is wrong.</p>"
        + note
        + f"<div class='figure'>{drift_svg(drift)}</div>"
        + (f"<p>Critical days (strongest feature):</p><ul>{listing}</ul>" if days else "")
    )


def section_serving(inputs: SiteInputs) -> str:
    report = inputs.reports["loadtest"]
    if report is None:
        return "<p>No load test report in this build (<code>make loadtest</code>).</p>"
    return (
        "<p>The API scores one transaction per request with the same feature code as the "
        "batch run. Redis holds a response cache and each card's recent history; when Redis "
        "is slow or down the API still answers, flagged <code>degraded</code>. The report "
        "below is the load test of scenarios A (cache off), B (cache on) and C (Redis stopped "
        "in the middle), with the hardware it ran on.</p>"
        + report_html(report, inputs.cfg, "Load test report", open_=True)
    )


def section_agent(inputs: SiteInputs) -> str:
    return (
        "<p>A language model that may only answer from four read-only tools "
        "(<code>get_model_metrics</code>, <code>get_drift_summary</code>, "
        "<code>list_risky_transactions</code>, <code>score_transaction</code>) and must cite "
        "the tool call behind every number. It cannot change thresholds, models or data. The "
        "evaluation checks are mechanical (tools called, citations, keywords); the report "
        "contains every answer.</p>"
        + report_html(inputs.reports["agent"], inputs.cfg, "Agent evaluation report")
    )


def section_bigquery(inputs: SiteInputs) -> str:
    if not inputs.bigquery_markdown:
        return ""
    return (
        "<h2 id='bigquery'>BigQuery</h2><p>The warehouse has a DuckDB backend (default, "
        "offline) and a BigQuery backend behind the same interface. The BigQuery run below "
        "is a separate run, on synthetic data.</p>"
        f"<div class='report'>{markdown_html(inputs.bigquery_markdown)}</div>"
    )


def render(inputs: SiteInputs) -> str:
    ov = inputs.overview
    source = SOURCE_LABELS.get(ov.model_data_source or "", ov.model_data_source or "unknown")
    badges = [
        f"<span>{esc(source)}</span>",
        f"<span>warehouse: {esc(inputs.cfg.warehouse_backend)}</span>",
        f"<span>active model: {esc(ov.current_model)}</span>",
    ]
    if ov.simulated_days:
        badges.append(f"<span class='warn'>{ov.simulated_days} days of simulated drift</span>")
    repo = (
        f" &middot; <a href='{esc(inputs.repo_url)}'>source on GitHub</a>"
        if inputs.repo_url
        else ""
    )
    nav = "".join(
        f"<a href='#{k}'>{v}</a>"
        for k, v in [
            ("architecture", "Architecture"),
            ("models", "Models"),
            ("batch", "Batch"),
            ("drift", "Drift"),
            ("serving", "Serving"),
            ("agent", "Agent"),
        ]
    )
    if inputs.bigquery_markdown:
        nav += "<a href='#bigquery'>BigQuery</a>"
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Risk Scoring Platform: results</title>
<style>{STYLE}</style></head>
<body>
<header><div>
<h1>Risk Scoring Platform</h1>
<p class="lead">Fraud scoring for card transactions in two modes: a daily batch pipeline
(Airflow, warehouse partitioned by date) and an online API (FastAPI, Redis cache, graceful
degradation). Around them: a release gate for new models, drift monitoring, rollout and
rollback, and a read-only analyst agent. This page is a snapshot of one run.</p>
<div class="badges">{"".join(badges)}</div>
<p class="meta">Built {esc(inputs.built_at.strftime("%Y-%m-%d %H:%M UTC"))} from commit
{esc(inputs.git_commit)}{repo}. Dates use a synthetic calendar (day 0 =
{esc(inputs.cfg.start_date)}); they are not real transaction dates.</p>
<nav>{nav}</nav>
</div></header>
<main>
{headline(inputs)}
<h2 id="architecture">Architecture</h2>
<p>Training, batch scoring and online scoring import the same feature module, so a feature
has one definition. The release gate checks this by comparing the batch and online paths.</p>
{flows_html()}
<h2 id="models">Models and release gate</h2>
{section_models(inputs)}
<h2 id="batch">Batch results</h2>
{section_batch(inputs)}
<h2 id="drift">Drift</h2>
{section_drift(inputs)}
<h2 id="serving">Online serving</h2>
{section_serving(inputs)}
<h2 id="agent">Analyst agent</h2>
{section_agent(inputs)}
{section_bigquery(inputs)}
<footer>Rebuild this page with <code>make site</code> (see the README). Interactive version
of the same data: <code>make ui</code>. Numbers are copied by the build from the models,
the warehouse and the report files; none are typed in by hand.</footer>
</main></body></html>
"""


def build(cfg: Config, out: Path, repo_url: str | None = None) -> Path:
    page = render(collect(cfg, repo_url))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8", newline="\n")
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the static results page.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--config", type=Path, help="config file (default: the normal one)")
    group.add_argument("--demo", action="store_true", help="use the results of `make demo`")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="default site/index.html")
    parser.add_argument("--repo-url", help="link to the source (default: from `git remote`)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")
    try:
        path = data.demo_config_path() if args.demo else args.config
        cfg = load_config(path) if path else load_config()
    except (ConfigError, data.DemoNotFoundError) as exc:
        logger.error("site_failed reason=%s", exc)
        return 1
    out = build(cfg, args.out, args.repo_url)
    logger.info("site_written path=%s bytes=%d", out, out.stat().st_size)
    return 0


if __name__ == "__main__":
    sys.exit(main())
