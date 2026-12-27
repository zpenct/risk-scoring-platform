"""Streamlit dashboard of the platform (``make ui``). Read-only.

Run: ``streamlit run src/riskplat/ui/app.py [-- --config FILE]``. Without ``--config`` the
usual configuration is used (``config/default.yaml`` plus ``.env``), so the dashboard shows the
same models and warehouse as the other commands.

Pages: overview, models and release gate, batch results, drift, a scoring playground (the real
API in process, in-memory Redis) and the analyst agent (needs ``LLM_API_KEY``).
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from riskplat.config import Config, ConfigError, load_config
from riskplat.mcp_server.tools import AnalystTools, is_error
from riskplat.ui import data
from riskplat.ui.playground import Playground

PAGES = (
    "Overview",
    "Models and release gate",
    "Batch results",
    "Drift",
    "Score a transaction",
    "Ask the agent",
)
CONFIG_PATH_KEY = "config_path"  # session state key; tests set it instead of --config
PAGE_KEY = "page"
BODY_KEY = "playground_body"
CHAT_KEY = "agent_chat"
DATA_TTL_SECONDS = 60
TOP_N_DEFAULT = 10
STATUS_COLORS = {"ok": "#4c9f70", "warn": "#e0a030", "critical": "#d64545"}
DATA_SOURCE_LABEL = {
    "real": "real data (IEEE-CIS)",
    "synthetic": "synthetic data",
}
EXAMPLE_QUESTIONS = (
    "Is the model drifting? Which features?",
    "What are the 5 riskiest transactions on the last scored day?",
    "How does model v2 compare with v1 on the test split?",
)

ARCHITECTURE_DOT = """
digraph {
  rankdir=LR; node [shape=box, style="rounded,filled", fillcolor="#f4f6f8", fontsize=11];
  data [label="Transactions\\n(IEEE-CIS or synthetic)"];
  feats [label="riskplat.features\\n(one code path)", fillcolor="#e3eefc"];
  train [label="Training\\nv1 logistic, v2 LightGBM"];
  gate [label="Release gate\\n(blockers, warnings)"];
  models [label="models/ + CURRENT"];
  batch [label="Airflow daily_scoring\\nbuild, predict, publish, check"];
  wh [label="Warehouse\\nDuckDB or BigQuery", fillcolor="#e3eefc"];
  drift [label="Drift monitor\\nPSI per feature"];
  api [label="FastAPI /score\\nRedis cache + card history"];
  mcp [label="MCP tools\\n(read-only)"];
  agent [label="Analyst agent\\n(LLM)"];
  data -> feats -> train -> gate -> models;
  models -> batch; models -> api; feats -> batch; feats -> api;
  batch -> wh -> drift -> wh;
  wh -> mcp; models -> mcp; mcp -> agent;
}
"""


# ---------------------------------------------------------------------------------------------
# Configuration and shared resources


def config_path() -> str | None:
    """Config file from the command line (after ``--``) or the session override (tests).

    ``--config FILE`` uses that file; ``--demo`` uses the results of ``make demo``; neither
    uses the normal configuration (``None``).
    """
    if CONFIG_PATH_KEY in st.session_state:
        return st.session_state[CONFIG_PATH_KEY]
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--config")
    parser.add_argument("--demo", action="store_true")
    args, _ = parser.parse_known_args(sys.argv[1:])
    if args.demo:
        return str(data.demo_config_path())
    return args.config


LLM_SETTINGS = ("llm_api_key", "llm_base_url", "llm_model")


@st.cache_resource(show_spinner=False)
def get_config(path: str | None) -> Config:
    """The normal configuration, or ``path``. A config file outside the repository root does
    not read the repository's ``.env``; only the LLM settings are taken from it, so the agent
    page works while warehouse and data settings stay those of ``path``."""
    if not path:
        return load_config()
    cfg = load_config(Path(path))
    if cfg.llm_api_key is not None:
        return cfg
    try:
        repo = load_config()
    except ConfigError:
        return cfg
    return cfg.model_copy(update={name: getattr(repo, name) for name in LLM_SETTINGS})


@st.cache_resource(show_spinner=False)
def get_tools(path: str | None) -> AnalystTools:
    return data.open_tools(get_config(path))


@st.cache_resource(show_spinner="Starting the scoring API in process ...")
def get_playground(path: str | None) -> Playground:
    return Playground(get_config(path))


@st.cache_data(ttl=DATA_TTL_SECONDS, show_spinner=False)
def cached_overview(path: str | None) -> data.Overview:
    return data.overview(get_config(path), get_tools(path))


@st.cache_data(ttl=DATA_TTL_SECONDS, show_spinner=False)
def cached_daily(path: str | None) -> pd.DataFrame:
    return data.daily_totals(get_tools(path))


@st.cache_data(ttl=DATA_TTL_SECONDS, show_spinner=False)
def cached_drift(path: str | None) -> pd.DataFrame:
    return data.drift_rows(get_tools(path))


@st.cache_data(ttl=DATA_TTL_SECONDS, show_spinner=False)
def cached_models(path: str | None, versions: tuple[str, ...]) -> pd.DataFrame:
    return data.model_table(get_tools(path), list(versions))


# ---------------------------------------------------------------------------------------------
# Small helpers


def source_label(source: str | None) -> str:
    return DATA_SOURCE_LABEL.get(source or "", source or "unknown data")


def show_problems(overview: data.Overview) -> None:
    for problem in overview.problems:
        st.warning(problem)


def open_in_playground(path: str | None, transaction_id: int, day: Any) -> None:
    """Button callback (runs before the rerun, so it may change the page widget's state)."""
    cfg = get_config(path)
    body = data.request_from_warehouse(get_tools(path), cfg, transaction_id, day)
    if body is None:
        st.session_state["playground_notice"] = "That transaction is not in features_daily."
        return
    st.session_state[BODY_KEY] = body
    st.session_state.pop("playground_result", None)
    st.session_state["playground_notice"] = (
        f"Loaded transaction {transaction_id} of {day} from features_daily. The time is "
        "rebuilt to the hour, and this page's Redis has no history of the card, so the score "
        "can differ from the batch score."
    )
    st.session_state[PAGE_KEY] = "Score a transaction"


def pct(value: float) -> str:
    return f"{value:.2%}"


# ---------------------------------------------------------------------------------------------
# Pages


def page_overview(path: str | None, cfg: Config, overview: data.Overview) -> None:
    st.header("Fraud risk scoring platform")
    st.write(
        "Every card transaction gets a fraud **score** from 0 to 1. Above the model's "
        "**threshold** the decision is `block`, otherwise `allow`. The same features feed a "
        "daily batch run (results in the warehouse) and an online API (answers in "
        "milliseconds). Around that: a release gate for new models, drift monitoring, and a "
        "read-only agent that answers analysts' questions from the same data."
    )
    show_problems(overview)
    cols = st.columns(4)
    cols[0].metric("Active model", overview.current_model or "none")
    cols[1].metric("Days scored", f"{overview.days_scored}")
    cols[2].metric("Transactions scored", f"{overview.rows_scored:,}")
    blocked = overview.rows_blocked / overview.rows_scored if overview.rows_scored else 0.0
    cols[3].metric("Blocked", f"{overview.rows_blocked:,}", pct(blocked), delta_color="off")
    if overview.has_batch_results:
        st.caption(
            f"Batch results {overview.first_day} to {overview.last_day}. "
            f"Drift: {overview.critical_days} of {overview.drift_days} days with a critical "
            f"feature, {overview.simulated_days} days with simulated drift."
        )
    st.subheader("How the parts fit together")
    st.graphviz_chart(ARCHITECTURE_DOT)
    st.subheader("What each page shows")
    st.markdown(
        "- **Models and release gate:** v1 against v2 on time-based splits, and why v2 may "
        "replace v1.\n"
        "- **Batch results:** what the daily pipeline wrote to the warehouse, and the riskiest "
        "transactions of a day.\n"
        "- **Drift:** whether today's data still looks like the training data (PSI).\n"
        "- **Score a transaction:** send a transaction to the real scoring API (run in this "
        "process with an in-memory Redis) and watch the cache and the card history work.\n"
        "- **Ask the agent:** questions in plain language, answered from the four read-only "
        "tools, with the source of every number."
    )
    st.info(
        "Dates are a synthetic calendar: the dataset only has seconds from an unknown start, "
        f"mapped to {cfg.start_date} as day 0. They are not real transaction dates."
    )


def page_models(path: str | None, cfg: Config, overview: data.Overview) -> None:
    st.header("Models and release gate")
    table = cached_models(path, tuple(overview.model_versions))
    if table.empty:
        st.warning("No trained models found. Run `make train`.")
        return
    sources = sorted(set(table["data_source"].dropna()))
    st.write(
        "Two models are trained on the same features: **v1**, a logistic regression (the "
        "previous model), and **v2**, LightGBM (the candidate). Splits are by time: train on "
        "the earliest days, choose the threshold on validation, report on test once. "
        f"Trained on {', '.join(source_label(s) for s in sources)}."
    )
    st.caption(
        "PR-AUC measures how well fraud is ranked above normal transactions (the base rate is "
        "about 3.5%, so accuracy would be misleading). Expected cost counts a missed fraud as "
        f"{table['cost_ratio'].iloc[0]:g} times a wrongly blocked transaction (an assumption)."
    )
    chart = (
        alt.Chart(table)
        .mark_bar()
        .encode(
            x=alt.X("split:N", sort=list(data.SPLITS), title=None),
            xOffset="version:N",
            y=alt.Y("pr_auc:Q", title="PR-AUC"),
            color=alt.Color("version:N"),
            tooltip=["version", "split", alt.Tooltip("pr_auc:Q", format=".3f")],
        )
        .properties(height=260)
    )
    st.altair_chart(chart, width="stretch")
    shown = table[table["split"] != "train"][
        [
            "version",
            "current",
            "model_type",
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
    ]
    st.dataframe(
        shown,
        hide_index=True,
        width="stretch",
        column_config={
            "fraud_rate": st.column_config.NumberColumn(format="percent"),
            "pr_auc": st.column_config.NumberColumn(format="%.3f"),
            "recall_at_precision_90": st.column_config.NumberColumn(format="%.3f"),
            "threshold": st.column_config.NumberColumn(format="%.4f"),
            "expected_cost": st.column_config.NumberColumn(format="%,.0f"),
        },
    )
    train_rows = table[table["split"] == "train"][["version", "pr_auc"]]
    st.caption(
        "Train PR-AUC (not shown above): "
        + ", ".join(f"{r.version} {r.pr_auc:.3f}" for r in train_rows.itertuples())
        + ". A large gap to validation means the model overfits the training days."
    )
    figures = sorted((cfg.reports_dir / "figures").glob("threshold_*.png"))
    if figures:
        st.subheader("Threshold choice on validation")
        cols = st.columns(len(figures))
        for col, figure in zip(cols, figures, strict=True):
            col.image(str(figure), caption=figure.stem)
    st.subheader("Release gate report")
    report = data.latest_report(cfg, data.RELEASES_DIR)
    if report is None:
        st.info("No release report yet. Run `make validate`.")
    else:
        st.caption(
            f"From {report.relative_to(cfg.root) if report.is_relative_to(cfg.root) else report}"
        )
        with st.container(border=True):
            st.markdown(report.read_text(encoding="utf-8"))


def page_batch(path: str | None, cfg: Config, overview: data.Overview) -> None:
    st.header("Batch results")
    st.write(
        "Each day the Airflow DAG `daily_scoring` builds the features of that day's "
        "transactions, scores them with the active model and overwrites that day's partition "
        f"in the warehouse (here: **{cfg.warehouse_backend}**). Running a day twice gives the "
        "same rows."
    )
    daily = cached_daily(path)
    if daily.empty:
        show_problems(overview)
        return
    base = alt.Chart(daily).encode(x=alt.X("score_date:T", title=None))
    bars = base.mark_bar(opacity=0.35).encode(y=alt.Y("scored:Q", title="Transactions"))
    line = base.mark_line(point=True, color="#d64545").encode(
        y=alt.Y("block_rate:Q", title="Blocked share", axis=alt.Axis(format="%")),
        tooltip=[
            alt.Tooltip("score_date:T"),
            "scored",
            "blocked",
            alt.Tooltip("block_rate:Q", format=".2%"),
        ],
    )
    st.altair_chart(
        alt.layer(bars, line).resolve_scale(y="independent").properties(height=280),
        width="stretch",
    )
    days = list(daily["score_date"])
    day = st.select_slider("Day", options=days, value=days[-1])
    top_n = st.number_input("How many", min_value=1, max_value=100, value=TOP_N_DEFAULT)
    result = get_tools(path).list_risky_transactions(str(day), int(top_n))
    if is_error(result):
        st.error(result["error"]["message"])
        return
    st.caption(
        f"{result['total_scored']:,} transactions scored on {day}, "
        f"{result['total_blocked']:,} blocked. The table lists the highest scores."
    )
    risky = pd.DataFrame(result["transactions"])
    st.dataframe(
        risky,
        hide_index=True,
        width="stretch",
        column_config={"score": st.column_config.ProgressColumn(min_value=0.0, max_value=1.0)},
    )
    choice = st.selectbox("Open one in the scoring playground", risky["transaction_id"])
    st.button(
        "Score it again online",
        on_click=open_in_playground,
        args=(path, int(choice), day),
    )


def drift_heatmap(drift: pd.DataFrame) -> alt.Chart:
    return (
        alt.Chart(drift)
        .mark_rect()
        .encode(
            x=alt.X("score_date:O", title=None, axis=alt.Axis(labelAngle=-60)),
            y=alt.Y("feature:N", title=None),
            color=alt.Color(
                "status:N",
                scale=alt.Scale(domain=list(STATUS_COLORS), range=list(STATUS_COLORS.values())),
            ),
            tooltip=[
                "score_date",
                "feature",
                alt.Tooltip("psi:Q", format=".3f"),
                "status",
                "simulated",
            ],
        )
        .properties(height=260)
    )


def page_drift(path: str | None, cfg: Config, overview: data.Overview) -> None:
    st.header("Drift")
    warn, critical = cfg.drift.warn_threshold, cfg.drift.critical_threshold
    st.write(
        "For each scored day the monitor compares the distribution of each feature and of the "
        "score with the training data, using PSI (population stability index). "
        f"Below {warn} is `ok`, {warn} to {critical} is `warn`, above {critical} is "
        "`critical`. Drift is a reason to look, not proof that the model is wrong."
    )
    drift = cached_drift(path)
    if drift.empty:
        st.warning("No drift results. Run `make drift` after `make backfill`.")
        return
    st.altair_chart(drift_heatmap(drift), width="stretch")
    days = sorted(drift["score_date"].unique())
    critical_days = sorted(drift.loc[drift["status"] == "critical", "score_date"].unique())
    default = critical_days[-1] if critical_days else days[-1]
    day = st.select_slider("Day", options=days, value=default)
    summary = get_tools(path).get_drift_summary(str(day))
    if is_error(summary):
        st.error(summary["error"]["message"])
        return
    if summary["simulated"]:
        st.warning(
            "SIMULATED DRIFT: this day's transactions were changed on purpose to test "
            "detection. The drift is not real."
        )
    features = pd.DataFrame(summary["features"])
    bars = (
        alt.Chart(features)
        .mark_bar()
        .encode(
            x=alt.X("psi:Q", title="PSI"),
            y=alt.Y("feature:N", sort="-x", title=None),
            color=alt.Color(
                "status:N",
                scale=alt.Scale(domain=list(STATUS_COLORS), range=list(STATUS_COLORS.values())),
            ),
            tooltip=["feature", alt.Tooltip("psi:Q", format=".3f"), "status"],
        )
    )
    rules = (
        alt.Chart(pd.DataFrame({"psi": [warn, critical]}))
        .mark_rule(strokeDash=[4, 4])
        .encode(x="psi:Q")
    )
    st.altair_chart((bars + rules).properties(height=240), width="stretch")
    counts = summary["counts"]
    st.caption(
        f"{day}: {counts['critical']} critical, {counts['warn']} warn, {counts['ok']} ok. "
        "The PSI shows that a distribution moved, not why."
    )


def page_score(path: str | None, cfg: Config, overview: data.Overview) -> None:
    st.header("Score a transaction")
    st.write(
        "This sends a request to the real scoring API (`riskplat.serving.app`), run inside "
        "this page with an in-memory Redis instead of a real one. The answer is what "
        "`POST /score` returns."
    )
    if overview.current_model is None:
        show_problems(overview)
        return
    playground = get_playground(path)
    notice = st.session_state.pop("playground_notice", None)
    if notice:
        st.info(notice)
    if BODY_KEY not in st.session_state:
        st.session_state[BODY_KEY] = data.example_request()
    body: dict[str, Any] = dict(st.session_state[BODY_KEY])

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Transaction")
        cols = st.columns(3)
        body["transaction_amt"] = cols[0].number_input(
            "Amount (USD)", min_value=0.01, value=float(body["transaction_amt"])
        )
        products = ["W", "C", "R", "H", "S"]
        product = body.get("product_cd") or "W"
        body["product_cd"] = cols[1].selectbox(
            "Product code",
            products if product in products else [product, *products],
            index=(products.index(product) if product in products else 0),
        )
        devices = ["desktop", "mobile", None]
        device = body.get("device_type")
        body["device_type"] = cols[2].selectbox(
            "Device",
            devices,
            index=devices.index(device) if device in devices else 2,
            format_func=lambda v: "unknown" if v is None else v,
        )
        cols = st.columns(3)
        card_types = ["debit", "credit", None]
        card6 = body.get("card6")
        body["card6"] = cols[0].selectbox(
            "Card type",
            card_types,
            index=card_types.index(card6) if card6 in card_types else 2,
            format_func=lambda v: "unknown" if v is None else v,
        )
        body["c1"] = float(
            cols[1].number_input("C1 (a count)", min_value=0.0, value=float(body["c1"]))
        )
        d1 = body.get("d1")
        d1_value = cols[2].number_input(
            "D1 (days, empty = unknown)", value=None if d1 is None else float(d1), min_value=0.0
        )
        body["d1"] = None if d1_value is None else float(d1_value)
        with st.expander("Full request body"):
            st.json(body)
        st.session_state[BODY_KEY] = body

        redis_down = st.toggle("Simulate Redis down", value=False)
        playground.set_redis_down(redis_down)
        cols = st.columns(3)
        send = cols[0].button("Score", type="primary")
        again = cols[1].button("Send the same again")
        follow = cols[2].button("Next payment, same card (+1 min)")
        if follow:
            body["transaction_id"] = int(body["transaction_id"]) + 1
            body["transaction_dt"] = int(body["transaction_dt"]) + 60
            st.session_state[BODY_KEY] = body
        if send or again or follow:
            st.session_state["playground_result"] = playground.score(body)

    with right:
        st.subheader("Answer")
        result = st.session_state.get("playground_result")
        if result is None:
            st.info("Press **Score**.")
        elif result.status_code != 200:
            st.error(f"HTTP {result.status_code}")
            st.json(result.response)
        else:
            answer = result.response
            meta = get_tools(path).get_model_metrics(answer["model_version"])
            threshold = None if is_error(meta) else meta.get("threshold")
            blocked = answer["decision"] == "block"
            st.metric("Score", f"{answer['score']:.4f}")
            if threshold is not None:
                st.progress(min(answer["score"], 1.0), text=f"threshold {threshold:.4f}")
            (st.error if blocked else st.success)(f"Decision: **{answer['decision']}**")
            flags = st.columns(2)
            flags[0].metric("Cached", "yes" if answer["cached"] else "no")
            flags[1].metric("Degraded", "yes" if answer["degraded"] else "no")
            st.caption(f"Model {answer['model_version']} ({source_label(meta.get('data_source'))})")
            if answer["cached"]:
                st.caption("Answered from the Redis cache: the model was not called again.")
            if answer["degraded"]:
                st.caption(
                    "Redis was unreachable: the card history could not be read, so the "
                    "history features took their fallback values. The API still answered."
                )
            if result.features is not None:
                st.markdown("**Derived features used**")
                st.dataframe(pd.DataFrame([result.features]), hide_index=True, width="stretch")
                st.caption(
                    f"{result.history_events} earlier payments of this card were in Redis "
                    "for this request."
                )
    stats = playground.metrics()
    if stats["scored_requests"]:
        # cache_hit_rate and p95 are null until the first request.
        st.caption(
            f"Since the page started: {stats['scored_requests']} scored, cache hit rate "
            f"{stats['cache_hit_rate'] or 0:.0%}, {stats['degraded_requests']} degraded, "
            f"p95 {stats['latency_ms']['p95'] or 0:.1f} ms (in process, not a benchmark)."
        )


def ask_agent(cfg: Config, path: str | None, question: str) -> Any:
    from riskplat.agent.connect import connect_agent

    async def run() -> Any:
        server_config = Path(path) if path else None
        async with connect_agent(cfg, server_config=server_config) as agent:
            return await agent.ask(question)

    return asyncio.run(run())


def page_agent(path: str | None, cfg: Config, overview: data.Overview) -> None:
    st.header("Ask the agent")
    st.write(
        "The agent is a language model that may only answer from four read-only tools: "
        "`get_model_metrics`, `get_drift_summary`, `list_risky_transactions` and "
        "`score_transaction`. Every number must cite the tool call it came from. It cannot "
        "change thresholds, models or data."
    )
    if cfg.llm_api_key is None:
        st.warning(
            "No `LLM_API_KEY` is set, so the agent is off. Put a key in `.env` (see "
            "docs/SETUP.md, section LLM API key) and restart the dashboard."
        )
        report = data.latest_report(cfg, data.AGENT_REPORTS_DIR)
        if report is not None:
            with st.expander(f"Last evaluation report ({report.name})"):
                st.markdown(report.read_text(encoding="utf-8"))
        return
    st.caption(
        f"Model `{cfg.llm_model}` at {cfg.llm_base_url}. Each question is a paid API call and "
        "is answered on its own (no memory between questions)."
    )
    chat: list[dict[str, Any]] = st.session_state.setdefault(CHAT_KEY, [])
    for turn in chat:
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            st.markdown(turn["answer"])
            with st.expander(f"Tool calls ({len(turn['calls'])}), {turn['tokens']}"):
                for call in turn["calls"]:
                    st.markdown(f"`{call['label']}`" + (" (error)" if call["is_error"] else ""))
                    st.code(call["output"], language="json")
            for problem in turn["problems"]:
                st.warning(f"Citation problem: {problem}")
    cols = st.columns(len(EXAMPLE_QUESTIONS))
    picked = None
    for col, example in zip(cols, EXAMPLE_QUESTIONS, strict=True):
        if col.button(example):
            picked = example
    question = st.chat_input("Ask about models, drift or risky transactions") or picked
    if question:
        with st.spinner("The agent is calling tools ..."):
            try:
                answer = ask_agent(cfg, path, question)
            except Exception as exc:  # noqa: BLE001 - shown to the user, not raised
                st.error(f"The agent failed: {type(exc).__name__}: {exc}")
                return
        chat.append(
            {
                "question": question,
                "answer": answer.text or f"(no answer, status {answer.status})",
                "calls": [
                    {"label": c.label, "output": c.output, "is_error": c.is_error}
                    for c in answer.tool_calls
                ],
                "tokens": f"{answer.input_tokens} tokens in, {answer.output_tokens} out",
                "problems": list(answer.citation_problems),
            }
        )
        st.rerun()


RENDERERS = {
    "Overview": page_overview,
    "Models and release gate": page_models,
    "Batch results": page_batch,
    "Drift": page_drift,
    "Score a transaction": page_score,
    "Ask the agent": page_agent,
}


def sidebar(cfg: Config, overview: data.Overview) -> str:
    with st.sidebar:
        st.title("Risk scoring")
        page = st.radio("Page", PAGES, key=PAGE_KEY, label_visibility="collapsed")
        st.divider()
        st.caption("Looking at")
        st.markdown(
            f"- model **{overview.current_model or 'none'}**, "
            f"{source_label(overview.model_data_source)}\n"
            f"- warehouse **{cfg.warehouse_backend}**\n"
            f"- read-only: nothing on these pages changes models or data"
        )
        if overview.simulated_days:
            st.caption(f"{overview.simulated_days} days carry simulated drift (labelled).")
    return page


def main() -> None:
    st.set_page_config(page_title="Risk scoring platform", layout="wide")
    try:
        path = config_path()
    except data.DemoNotFoundError as exc:
        st.error(str(exc))
        return
    try:
        cfg = get_config(path)
    except ConfigError as exc:
        st.error(f"The configuration could not be loaded: {exc}")
        return
    overview = cached_overview(path)
    page = sidebar(cfg, overview)
    RENDERERS[page](path, cfg, overview)


main()
