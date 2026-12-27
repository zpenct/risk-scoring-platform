"""Altair charts shared by the dashboard and the static results page."""

from __future__ import annotations

import altair as alt
import pandas as pd

from riskplat.ui.data import SPLITS

STATUS_COLORS = {"ok": "#4c9f70", "warn": "#e0a030", "critical": "#d64545"}
BLOCK_RATE_COLOR = "#d64545"
FEATURE_LABEL_LIMIT = 220  # pixels; long feature names stay readable
HEATMAP_ROW_PX = 26
_STATUS_SCALE = alt.Scale(domain=list(STATUS_COLORS), range=list(STATUS_COLORS.values()))


def pr_auc_by_split(models: pd.DataFrame) -> alt.Chart:
    """PR-AUC of each model version on train, validation and test (``data.model_table``)."""
    return (
        alt.Chart(models)
        .mark_bar()
        .encode(
            x=alt.X("split:N", sort=list(SPLITS), title=None, axis=alt.Axis(labelAngle=0)),
            xOffset="version:N",
            y=alt.Y("pr_auc:Q", title="PR-AUC"),
            color=alt.Color("version:N"),
            tooltip=["version", "split", alt.Tooltip("pr_auc:Q", format=".3f")],
        )
        .properties(height=260)
    )


def daily_volume(daily: pd.DataFrame) -> alt.LayerChart:
    """Rows scored per day (bars) and the blocked share (line), from ``data.daily_totals``."""
    base = alt.Chart(daily).encode(x=alt.X("score_date:T", title=None))
    bars = base.mark_bar(opacity=0.35).encode(y=alt.Y("scored:Q", title="Transactions"))
    line = base.mark_line(point=True, color=BLOCK_RATE_COLOR).encode(
        y=alt.Y("block_rate:Q", title="Blocked share", axis=alt.Axis(format="%")),
        tooltip=[
            alt.Tooltip("score_date:T"),
            "scored",
            "blocked",
            alt.Tooltip("block_rate:Q", format=".2%"),
        ],
    )
    return alt.layer(bars, line).resolve_scale(y="independent").properties(height=280)


def drift_heatmap(drift: pd.DataFrame) -> alt.Chart:
    """Status of every feature on every day (``data.drift_rows``)."""
    # Dates as text: an ordinal axis of date objects would show epoch milliseconds.
    frame = drift.assign(score_date=drift["score_date"].astype(str))
    rows = frame["feature"].nunique()
    return (
        alt.Chart(frame)
        .mark_rect()
        .encode(
            x=alt.X("score_date:O", title=None, axis=alt.Axis(labelAngle=-60)),
            y=alt.Y("feature:N", title=None, axis=alt.Axis(labelLimit=FEATURE_LABEL_LIMIT)),
            color=alt.Color("status:N", scale=_STATUS_SCALE),
            tooltip=[
                "score_date",
                "feature",
                alt.Tooltip("psi:Q", format=".3f"),
                "status",
                "simulated",
            ],
        )
        .properties(height=HEATMAP_ROW_PX * rows)
    )


def drift_on_day(features: pd.DataFrame, warn: float, critical: float) -> alt.LayerChart:
    """PSI per feature on one day, with the warn and critical limits as dashed lines."""
    bars = (
        alt.Chart(features)
        .mark_bar()
        .encode(
            x=alt.X("psi:Q", title="PSI"),
            y=alt.Y(
                "feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=FEATURE_LABEL_LIMIT)
            ),
            color=alt.Color("status:N", scale=_STATUS_SCALE),
            tooltip=["feature", alt.Tooltip("psi:Q", format=".3f"), "status"],
        )
    )
    rules = (
        alt.Chart(pd.DataFrame({"psi": [warn, critical]}))
        .mark_rule(strokeDash=[4, 4])
        .encode(x="psi:Q")
    )
    return (bars + rules).properties(height=240)
