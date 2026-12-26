"""Reusable Plotly chart builders with a cohesive maritime theme."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from src.core import PERIOD_ORDER, SEASON_ORDER, WEEKDAY_ORDER

PALETTE = {
    "primary": "#0B5C75",
    "secondary": "#1D8A99",
    "accent": "#F4A261",
    "danger": "#D1495B",
    "slate": "#264653",
    "muted": "#8FA6B2",
    "band": "rgba(11, 92, 117, 0.14)",
    "band_accent": "rgba(244, 162, 97, 0.22)",
}

LAYOUT_BASE = dict(
    template="plotly_white",
    margin=dict(l=24, r=24, t=48, b=24),
    font=dict(family="Inter, Segoe UI, sans-serif", size=12, color="#1F2D36"),
    legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1.0),
    hovermode="x unified",
)


def _style(fig: go.Figure, height: int = 380, hovermode: str | None = None) -> go.Figure:
    layout = dict(LAYOUT_BASE, height=height)
    if hovermode is not None:
        layout["hovermode"] = hovermode
    fig.update_layout(**layout)
    return fig


def heatmap(frame: pd.DataFrame, col: str, title: str, label: str | None = None) -> go.Figure:
    """Weekday × Hour heatmap for OLI, low-activity %, or ticket volume."""
    p = (
        frame.pivot_table(index="weekday", columns="hour", values=col, aggfunc="mean")
        .reindex(WEEKDAY_ORDER)
    )
    fig = px.imshow(
        p,
        aspect="auto",
        color_continuous_scale="Teal",
        title=title,
        labels={"color": label or title, "x": "Hour of day", "y": ""},
    )
    return _style(fig, height=360, hovermode="closest")


def month_weekday_heatmap(frame: pd.DataFrame, title: str = "Mean daily activity: Month × Weekday") -> go.Figure:
    """Month × Weekday heatmap built from daily totals."""
    daily_w = frame.groupby(["date", "month", "weekday"])["total"].sum().reset_index()
    p = daily_w.pivot_table(index="weekday", columns="month", values="total", aggfunc="mean").reindex(WEEKDAY_ORDER)
    fig = px.imshow(
        p,
        aspect="auto",
        color_continuous_scale="Teal",
        title=title,
        labels={"color": "Mean daily tickets", "x": "Month", "y": ""},
    )
    return _style(fig, height=340, hovermode="closest")


def yearly_sales_redemptions(d: pd.DataFrame) -> go.Figure:
    y = d.groupby("year")[["sales_count", "redemption_count"]].sum().reset_index()
    fig = px.bar(
        y,
        x="year",
        y=["sales_count", "redemption_count"],
        barmode="group",
        title="Annual ticket volume (2015 starts in May)",
        color_discrete_map={
            "sales_count": PALETTE["primary"],
            "redemption_count": PALETTE["accent"],
        },
        labels={"value": "Tickets", "year": "Year", "variable": "Metric"},
    )
    fig.for_each_trace(
        lambda t: t.update(name="Sales" if t.name == "sales_count" else "Redemptions")
    )
    return _style(fig, height=360, hovermode="x unified")


def daily_trend_with_rolling(day_df: pd.DataFrame, title: str = "Daily activity & 30-day rolling mean") -> go.Figure:
    s = day_df["total"].asfreq("D")
    roll = s.rolling(30, min_periods=7).mean()
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=s.index,
            y=s.values,
            name="Daily total",
            mode="lines",
            line=dict(color="rgba(143, 166, 178, 0.55)", width=1),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=roll.index,
            y=roll.values,
            name="30-day mean",
            mode="lines",
            line=dict(color=PALETTE["primary"], width=2.5),
        )
    )
    fig.update_layout(title=title, xaxis_title="", yaxis_title="Tickets")
    return _style(fig, height=360)


def rolling_band_chart(day_df: pd.DataFrame) -> go.Figure:
    s = day_df["total"].asfreq("D")
    r = s.rolling(30, min_periods=7)
    mean = r.mean()
    std = r.std()
    upper = mean + std
    lower = (mean - std).clip(lower=0)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=upper.index,
            y=upper.values,
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=lower.index,
            y=lower.values,
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=PALETTE["band"],
            name="±1 SD band",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=mean.index,
            y=mean.values,
            mode="lines",
            name="30-day mean",
            line=dict(color=PALETTE["primary"], width=2.5),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=std.index,
            y=std.values,
            mode="lines",
            name="30-day std dev",
            line=dict(color=PALETTE["accent"], width=1.8, dash="dot"),
        )
    )
    fig.update_layout(title="Rolling 30-day daily activity & volatility", yaxis_title="Tickets")
    return _style(fig, height=340)


def yoy_overlay(day_df: pd.DataFrame, years: list[int]) -> go.Figure:
    """Compare selected years day-by-day on a shared month-day axis."""
    fig = go.Figure()
    if day_df.empty:
        return _style(fig, height=360)
    tmp = day_df[["total"]].copy()
    tmp["year"] = tmp.index.year
    tmp["doy"] = tmp.index.dayofyear
    colors = px.colors.qualitative.Safe
    for i, yr in enumerate(sorted(years)):
        sub = tmp.loc[tmp["year"] == yr].sort_values("doy")
        if sub.empty:
            continue
        roll = sub["total"].rolling(7, min_periods=1).mean()
        fig.add_trace(
            go.Scatter(
                x=sub["doy"],
                y=roll.values,
                mode="lines",
                name=str(yr),
                line=dict(width=2, color=colors[i % len(colors)]),
            )
        )
    fig.update_layout(
        title="Year-over-year overlay (7-day smoothed daily activity)",
        xaxis_title="Day of year (1 = Jan 1, 182 ≈ Jul 1)",
        yaxis_title="Daily tickets",
    )
    return _style(fig, height=360)


def hourly_demand_profile(prof: pd.DataFrame) -> go.Figure:
    """Weekday vs weekend hourly curves with P90 upper reference."""
    fig = go.Figure()
    color_map = {"Weekday": PALETTE["primary"], "Weekend": PALETTE["accent"]}
    for dt in ("Weekday", "Weekend"):
        sub = prof.loc[prof["day_type"] == dt].sort_values("hour")
        if sub.empty:
            continue
        col = color_map[dt]
        fig.add_trace(
            go.Scatter(
                x=sub["hour"],
                y=sub["p50"],
                mode="lines+markers",
                name=f"{dt} median (P50)",
                line=dict(color=col, width=2.5),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=sub["hour"],
                y=sub["p90"],
                mode="lines",
                name=f"{dt} peak (P90)",
                line=dict(color=col, width=1.6, dash="dash"),
            )
        )
    fig.update_layout(
        title="Hourly demand profile: Weekday vs Weekend (P50 & P90 per 15-min interval)",
        xaxis_title="Hour of day",
        yaxis_title="Tickets per 15-min interval",
    )
    return _style(fig, height=380)


def seasonal_bar(d: pd.DataFrame) -> go.Figure:
    day = (
        d.groupby(["year", "season", "date"])["total"]
        .sum()
        .groupby(["year", "season"])
        .mean()
        .reset_index()
    )
    fig = px.bar(
        day,
        x="year",
        y="total",
        color="season",
        barmode="group",
        category_orders={"season": SEASON_ORDER},
        color_discrete_map={
            "Spring": "#52B788",
            "Summer": "#F4A261",
            "Autumn": "#E76F51",
            "Winter": "#0B5C75",
        },
        title="Average daily activity by year & season",
        labels={"total": "Avg daily tickets", "year": "Year", "season": "Season"},
    )
    return _style(fig, height=380, hovermode="x unified")


def weekend_boxplot(day_df: pd.DataFrame) -> go.Figure:
    tmp = day_df[["total"]].copy()
    tmp["day_type"] = ["Weekend" if d >= 5 else "Weekday" for d in tmp.index.dayofweek]
    fig = px.box(
        tmp,
        x="day_type",
        y="total",
        color="day_type",
        color_discrete_map={"Weekday": PALETTE["primary"], "Weekend": PALETTE["accent"]},
        title="Daily ticket distribution: Weekday vs Weekend",
        labels={"total": "Daily tickets", "day_type": ""},
    )
    fig.update_layout(showlegend=False)
    return _style(fig, height=340, hovermode="closest")


def category_bar(d: pd.DataFrame, col: str, title: str) -> go.Figure:
    agg = d.groupby(col)["total"].mean().reset_index()
    orders = None
    if col == "weekday":
        orders = {col: WEEKDAY_ORDER}
    elif col == "period":
        orders = {col: PERIOD_ORDER}
    fig = px.bar(
        agg,
        x=col,
        y="total",
        category_orders=orders,
        title=title,
        color_discrete_sequence=[PALETTE["secondary"]],
        labels={"total": "Mean tickets / 15-min", col: col.replace("_", " ").title()},
    )
    return _style(fig, height=310, hovermode="closest")


def anomaly_scatter(anom_df: pd.DataFrame) -> go.Figure:
    df = anom_df.reset_index()
    fig = px.scatter(
        df,
        x="date",
        y="total",
        color="severity",
        color_discrete_map={
            "Normal": "rgba(143, 166, 178, 0.45)",
            "High Spike": PALETTE["danger"],
            "Low Drop": PALETTE["accent"],
        },
        hover_data=["anomaly_score", "month_median", "pct_vs_month_median"],
        title="Isolation Forest daily anomalies (spike vs drop)",
        labels={"total": "Daily tickets", "date": "Date", "severity": "Classification"},
    )
    fig.update_traces(marker=dict(size=6))
    return _style(fig, height=400, hovermode="closest")


def anomaly_score_hist(anom_df: pd.DataFrame) -> go.Figure:
    fig = px.histogram(
        anom_df,
        x="anomaly_score",
        color="severity",
        nbins=40,
        color_discrete_map={
            "Normal": PALETTE["muted"],
            "High Spike": PALETTE["danger"],
            "Low Drop": PALETTE["accent"],
        },
        title="Isolation Forest anomaly score distribution",
        labels={"anomaly_score": "Anomaly score (higher = more unusual)"},
    )
    return _style(fig, height=310, hovermode="closest")


def forecast_backtest_chart(out: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=out.index,
            y=out["actual"],
            name="Actual",
            mode="lines",
            line=dict(color=PALETTE["slate"], width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=out.index,
            y=out["model"],
            name="HistGradientBoosting",
            mode="lines",
            line=dict(color=PALETTE["primary"], width=2.2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=out.index,
            y=out["same_day_last_year"],
            name="Same day last year",
            mode="lines",
            line=dict(color=PALETTE["accent"], width=1.4, dash="dot"),
        )
    )
    fig.update_layout(title="Backtest: Actual vs Predicted daily activity", yaxis_title="Daily tickets")
    return _style(fig, height=380)


def residual_chart(out: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=out.index,
            y=out["residual"],
            name="Residual (Actual − Predicted)",
            marker_color=[PALETTE["primary"] if v >= 0 else PALETTE["danger"] for v in out["residual"]],
        )
    )
    fig.update_layout(title="Forecast residuals over backtest window", yaxis_title="Error (tickets)")
    return _style(fig, height=280)


def forward_forecast_chart(hist_day: pd.DataFrame, fut: pd.DataFrame) -> go.Figure:
    recent = hist_day["total"].tail(90)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=recent.index,
            y=recent.values,
            name="Recent actual (last 90d)",
            mode="lines",
            line=dict(color=PALETTE["slate"], width=1.8),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fut["date"],
            y=fut["upper_p90"],
            mode="lines",
            line=dict(width=0),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fut["date"],
            y=fut["lower_p10"],
            mode="lines",
            line=dict(width=0),
            fill="tonexty",
            fillcolor=PALETTE["band_accent"],
            name="P10–P90 empirical band",
            hoverinfo="skip",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fut["date"],
            y=fut["predicted"],
            name="Forecast",
            mode="lines+markers",
            line=dict(color=PALETTE["accent"], width=2.5),
            marker=dict(size=4),
        )
    )
    fig.update_layout(
        title="Forward daily activity forecast with empirical P10–P90 band",
        yaxis_title="Daily tickets",
    )
    return _style(fig, height=360)
