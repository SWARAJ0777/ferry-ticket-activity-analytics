"""Interactive Streamlit analytics dashboard for Jack Layton Terminal ferry tickets."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from src import charts, core

st.set_page_config(
    page_title="Ferry Ticket Activity Analytics",
    page_icon="⛴️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Subtle maritime styling for KPI cards and clean typography
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.5rem; padding-bottom: 2.5rem; }
    div[data-testid="stMetric"] {
        background: #F4F8FA;
        border: 1px solid #DCE6EC;
        border-radius: 10px;
        padding: 12px 14px;
    }
    div[data-testid="stMetricLabel"] { color: #3A5563; font-size: 0.82rem; }
    div[data-testid="stMetricValue"] { color: #0B3A4A; font-weight: 700; }
    .insight-box {
        background: #EEF6F8;
        border-left: 4px solid #0B5C75;
        padding: 12px 16px;
        border-radius: 0 8px 8px 0;
        margin: 8px 0 14px 0;
        color: #1F2D36;
        font-size: 0.93rem;
    }
    .badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 12px;
        background: #DCEEF3;
        color: #0B5C75;
        font-size: 0.78rem;
        font-weight: 600;
        margin-right: 6px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner="Loading & auditing ticket dataset…")
def load_dataset(src):
    return core.load_with_audit(src)


@st.cache_data(show_spinner="Running Isolation Forest anomaly detection…")
def cached_anomalies(df: pd.DataFrame, contamination: float) -> pd.DataFrame:
    return core.anomalies(df, contamination=contamination)


@st.cache_data(show_spinner="Training forecast backtest & forward projection…")
def cached_forecast(df: pd.DataFrame, test_days: int, horizon_days: int):
    out, score = core.forecast(df, test_days=test_days)
    fut = core.forward_forecast(df, horizon_days=horizon_days, residuals=out["residual"])
    return out, score, fut


def show_chart(fig) -> None:
    st.plotly_chart(fig, width="stretch")


# ── Header ─────────────────────────────────────────────────────────────────────
st.title("⛴️ Jack Layton Terminal Ferry Ticket Activity")
st.caption(
    "Ticket sales & redemptions analytics — not vessel occupancy or passenger capacity utilisation. "
    "Alerts and anomaly flags are statistical indicators, not confirmed incidents."
)

# ── Data Source ────────────────────────────────────────────────────────────────
default_path = "data/tickets.csv"
uploaded = st.sidebar.file_uploader("Upload ticket CSV (optional)", type="csv")
try:
    all_data, audit = load_dataset(uploaded if uploaded is not None else default_path)
except (FileNotFoundError, ValueError) as exc:
    st.info(
        f"Upload a ticket CSV (`Timestamp`, `Sales Count`, `Redemption Count`) in the sidebar to begin. Details: {exc}"
    )
    st.stop()

lo_d, hi_d = all_data["date"].min().date(), all_data["date"].max().date()

# ── Sidebar Controls ───────────────────────────────────────────────────────────
st.sidebar.header("Filters")
preset = st.sidebar.selectbox(
    "Date range preset",
    ["All data", "Last 365 days", "Last 90 days", "Latest summer", "Custom"],
    index=0,
)
if preset == "All data":
    default_start, default_end = lo_d, hi_d
elif preset == "Last 365 days":
    default_start = max(lo_d, (pd.Timestamp(hi_d) - pd.Timedelta(days=364)).date())
    default_end = hi_d
elif preset == "Last 90 days":
    default_start = max(lo_d, (pd.Timestamp(hi_d) - pd.Timedelta(days=89)).date())
    default_end = hi_d
elif preset == "Latest summer":
    yr = hi_d.year
    cand_start, cand_end = pd.Timestamp(yr, 6, 1).date(), pd.Timestamp(yr, 8, 31).date()
    if cand_start > hi_d:
        yr -= 1
        cand_start, cand_end = pd.Timestamp(yr, 6, 1).date(), pd.Timestamp(yr, 8, 31).date()
    default_start, default_end = max(lo_d, cand_start), min(hi_d, cand_end)
else:
    default_start, default_end = lo_d, hi_d

if preset == "Custom":
    c1, c2 = st.sidebar.columns(2)
    start_d = c1.date_input("Start", default_start, min_value=lo_d, max_value=hi_d)
    end_d = c2.date_input("End", default_end, min_value=lo_d, max_value=hi_d)
else:
    start_d, end_d = default_start, default_end
    st.sidebar.caption(f"Range: **{start_d}** → **{end_d}**")

d = all_data.loc[all_data["date"].between(pd.Timestamp(start_d), pd.Timestamp(end_d))]

active_filters: list[str] = []
for col, label in [
    ("year", "Year"),
    ("month", "Month"),
    ("season", "Season"),
    ("day_type", "Day type"),
    ("period", "Time of day"),
]:
    opts = sorted(all_data[col].unique())
    pick = st.sidebar.multiselect(label, opts)
    if pick:
        d = d.loc[d[col].isin(pick)]
        active_filters.append(f"{label}: {len(pick)}")

st.sidebar.divider()
st.sidebar.header("Thresholds & Runs")
hp = st.sidebar.slider("High-activity percentile", 80, 99, 95)
lp = st.sidebar.slider("Low-activity percentile", 5, 50, 25)
min_run = st.sidebar.slider("Sustained run (15-min intervals)", 2, 24, 4, help="4 intervals = 1 hour")

high_thr = float(all_data["total"].quantile(hp / 100.0))
low_thr = float(all_data["total"].quantile(lp / 100.0))
cat = st.sidebar.multiselect("Activity category", ["High", "Normal", "Low"])

base = d  # kept unfiltered by category so run continuity & shares stay accurate
if cat:
    lab = pd.Series("Normal", index=d.index).mask(d["total"] <= low_thr, "Low").mask(d["total"] >= high_thr, "High")
    d = d.loc[lab.isin(cat)]
    active_filters.append(f"Category: {','.join(cat)}")

if d.empty:
    st.warning("No records match the current filters. Widen the date range or clear a filter.")
    st.stop()

st.sidebar.divider()
st.sidebar.caption(
    f"Showing **{len(d):,}** / {len(all_data):,} intervals  \n"
    f"High ≥ **{high_thr:,.0f}** · Low ≤ **{low_thr:,.0f}**  \n"
    f"Data coverage: **{audit['coverage_pct']}%** · RAM: **{audit['memory_mb']} MB**"
)

# Active filter badges
filter_text = f"<span class='badge'>{len(d):,} intervals</span><span class='badge'>{d['date'].nunique():,} days</span>"
for tag in active_filters:
    filter_text += f"<span class='badge'>{tag}</span>"
st.markdown(filter_text, unsafe_allow_html=True)

day_df = core.daily(d)
base_day_df = core.daily(base)
stats = core.statistical_summary(base)
ext = core.extended_kpis(base)

# ── Tabs ───────────────────────────────────────────────────────────────────────
tabs = st.tabs(
    [
        "Overview",
        "Timeline",
        "Congestion",
        "Low Activity",
        "Seasons & Time",
        "Anomalies",
        "Forecast",
        "Data & Methods",
    ]
)

# ── Tab 0: Overview ────────────────────────────────────────────────────────────
with tabs[0]:
    kpi_items = list(core.kpis(base, high_thr, low_thr).items())
    for row in (kpi_items[:4], kpi_items[4:]):
        for col_ui, (name, val) in zip(st.columns(4), row):
            col_ui.metric(name, f"{val:,}")

    if ext:
        s_cols = st.columns(4)
        s_cols[0].metric("Median daily activity", f"{ext['median_daily']:,}")
        s_cols[1].metric("Busiest day", ext["busiest_day"], f"{ext['busiest_day_total']:,} tickets")
        s_cols[2].metric("Peak 15-min interval", f"{ext['peak_interval_total']:,}", ext["peak_interval_time"])
        s_cols[3].metric("Busiest hour (mean)", f"{ext['busiest_hour']:02d}:00", f"P95: {ext['p95_interval']:,}")

    # Auto-generated executive takeaway
    bullets = []
    if stats.get("seasonal_ratio"):
        bullets.append(
            f"<strong>{stats['peak_season']}</strong> averages "
            f"<strong>{stats['seasonal_ratio']}×</strong> the daily volume of "
            f"<strong>{stats['lowest_season']}</strong>."
        )
    if stats.get("has_weekend_test"):
        bullets.append(
            f"Weekends average <strong>{stats['weekend_mean']:,}</strong> tickets/day vs "
            f"<strong>{stats['weekday_mean']:,}</strong> on weekdays "
            f"(<strong>{stats['weekend_to_weekday_ratio']}×</strong>, Mann-Whitney p={stats['mw_p']:.2e})."
        )
    bullets.append(
        f"Dataset spans <strong>{audit['start_date']}</strong> to <strong>{audit['end_date']}</strong> "
        f"with <strong>{audit['coverage_pct']}%</strong> 15-minute slot coverage."
    )
    st.markdown(f"<div class='insight-box'>{' &nbsp;•&nbsp; '.join(bullets)}</div>", unsafe_allow_html=True)

    c_left, c_right = st.columns(2)
    with c_left:
        show_chart(charts.yearly_sales_redemptions(d))
    with c_right:
        show_chart(charts.daily_trend_with_rolling(day_df))

    st.subheader("Top 10 busiest days in selection")
    top_days = base_day_df.nlargest(10, "total").reset_index()
    top_days["date"] = top_days["date"].dt.date
    top_days["mean_oli"] = top_days["mean_oli"].round(1)
    st.dataframe(
        top_days[["date", "total", "sales_count", "redemption_count", "peak_interval", "mean_oli"]],
        width="stretch",
        hide_index=True,
    )

# ── Tab 1: Timeline ────────────────────────────────────────────────────────────
with tabs[1]:
    ctrl1, ctrl2 = st.columns([2, 1])
    gran = ctrl1.radio("Granularity", ["Daily", "Weekly", "Hourly", "15-minute"], horizontal=True)
    metric_mode = ctrl2.selectbox("Series", ["Sales & Redemptions", "Total activity", "Net flow (Sales − Redemptions)"])

    if gran == "Daily":
        s_df = day_df[["sales_count", "redemption_count", "total", "net_flow"]]
    elif gran == "Weekly":
        s_df = core.weekly(d)[["sales_count", "redemption_count", "total", "net_flow"]]
    elif gran == "Hourly":
        s_df = d.groupby(d["interval_start"].dt.floor("h"))[
            ["sales_count", "redemption_count", "total", "net_flow"]
        ].sum()
    else:
        s_df = d.set_index("interval_start")[["sales_count", "redemption_count", "total", "net_flow"]]

    if len(s_df) > 5000:
        st.caption("Showing the latest 5,000 points for smooth rendering. Narrow the date range to inspect earlier intervals.")
        s_df = s_df.tail(5000)

    if metric_mode == "Sales & Redemptions":
        fig_tl = px.line(
            s_df[["sales_count", "redemption_count"]],
            title=f"{gran} sales and redemptions",
            color_discrete_map={"sales_count": charts.PALETTE["primary"], "redemption_count": charts.PALETTE["accent"]},
        )
    elif metric_mode == "Total activity":
        fig_tl = px.line(
            s_df[["total"]],
            title=f"{gran} total ticket activity",
            color_discrete_sequence=[charts.PALETTE["primary"]],
        )
    else:
        fig_tl = px.line(
            s_df[["net_flow"]],
            title=f"{gran} net flow (Sales − Redemptions)",
            color_discrete_sequence=[charts.PALETTE["secondary"]],
        )
    show_chart(charts._style(fig_tl, height=360))

    show_chart(charts.rolling_band_chart(day_df))

    avail_years = sorted(day_df.index.year.unique())
    if len(avail_years) > 1:
        default_yoy = avail_years[-min(4, len(avail_years)) :]
        pick_years = st.multiselect("Compare years (YoY overlay)", avail_years, default=default_yoy)
        if pick_years:
            show_chart(charts.yoy_overlay(day_df, pick_years))

# ── Tab 2: Congestion ──────────────────────────────────────────────────────────
with tabs[2]:
    c1, c2 = st.columns(2)
    with c1:
        show_chart(charts.heatmap(d, "oli", "Mean Operational Load Index (OLI)", label="OLI"))
    with c2:
        show_chart(charts.hourly_demand_profile(core.hourly_profile(base)))

    spike_thr = float(all_data["total"].quantile(0.999))
    spike_count = int((d["total"] > spike_thr).sum())
    runs_hi = core.runs(base, base["total"] >= high_thr, min_run)

    mc1, mc2, mc3 = st.columns(3)
    mc1.metric(f"High threshold (P{hp})", f"{high_thr:,.0f} / 15-min")
    mc2.metric("Sustained high runs", f"{len(runs_hi):,}", f"≥ {min_run * 15} min contiguous")
    mc3.metric(f"Extreme spikes (> P99.9 = {spike_thr:,.0f})", f"{spike_count:,}")

    if len(runs_hi):
        st.warning(f"{len(runs_hi):,} sustained runs at or above {high_thr:,.0f} tickets per 15-minute interval.")
    st.subheader("Sustained high-activity runs")
    st.dataframe(runs_hi.head(200), width="stretch", hide_index=True)
    if len(runs_hi):
        st.download_button(
            "Download high-activity runs (CSV)",
            runs_hi.to_csv(index=False),
            "high_activity_runs.csv",
            "text/csv",
        )

# ── Tab 3: Low Activity ────────────────────────────────────────────────────────
with tabs[3]:
    show_chart(charts.heatmap(base.assign(is_low=(base["total"] <= low_thr) * 100), "is_low", "Low-activity intervals (%)", label="% low"))
    st.caption("Low ticket activity alone does not justify cutting service. Unrecorded data gaps are never counted as idle.")

    runs_lo = core.runs(base, base["total"] <= low_thr, min_run)
    gaps = core.data_gaps(base, min_intervals=min_run)

    l1, l2 = st.columns(2)
    with l1:
        st.subheader(f"Sustained low-activity runs ({len(runs_lo):,})")
        st.dataframe(runs_lo.head(100), width="stretch", hide_index=True)
    with l2:
        st.subheader(f"Unrecorded data gaps ({len(gaps):,})")
        st.dataframe(gaps.head(100), width="stretch", hide_index=True)
        if len(gaps):
            st.caption(f"Longest unrecorded gap in selection: **{gaps['hours'].max():,.1f} hours**.")

# ── Tab 4: Seasons & Time ──────────────────────────────────────────────────────
with tabs[4]:
    threshold = st.number_input("Seasonal variation alert threshold (highest ÷ lowest)", 1.0, 50.0, 3.0, step=0.5)
    if stats.get("seasonal_ratio") and stats["seasonal_ratio"] >= threshold:
        st.warning(
            f"Seasonal swing alert: **{stats['peak_season']}** averages "
            f"**{stats['seasonal_ratio']}×** the daily activity of **{stats['lowest_season']}**."
        )

    c1, c2 = st.columns(2)
    with c1:
        show_chart(charts.seasonal_bar(d))
    with c2:
        show_chart(charts.month_weekday_heatmap(d))

    st.subheader("Weekend vs weekday statistical comparison")
    if stats.get("has_weekend_test"):
        sc1, sc2, sc3, sc4 = st.columns(4)
        sc1.metric("Weekend mean / day", f"{stats['weekend_mean']:,}", f"median {stats['weekend_median']:,}")
        sc2.metric("Weekday mean / day", f"{stats['weekday_mean']:,}", f"median {stats['weekday_median']:,}")
        sc3.metric("Ratio (Wknd ÷ Wkdy)", f"{stats['weekend_to_weekday_ratio']}×")
        sc4.metric("Rank-biserial effect", f"{stats['rank_biserial']:+.3f}", f"p = {stats['mw_p']:.2e}")
        st.caption(
            "Mann-Whitney U test (two-sided). Because daily totals are autocorrelated across consecutive days, "
            "treat the p-value as indicative alongside the rank-biserial effect size."
        )
        show_chart(charts.weekend_boxplot(base_day_df))
    else:
        st.info("Select a range containing at least 2 weekday and 2 weekend days for the statistical test.")

    row1 = st.columns(2)
    with row1[0]:
        show_chart(charts.category_bar(d, "month", "Mean tickets per 15-min by month"))
    with row1[1]:
        show_chart(charts.category_bar(d, "hour", "Mean tickets per 15-min by hour"))
    row2 = st.columns(3)
    with row2[0]:
        show_chart(charts.category_bar(d, "period", "By time-of-day period"))
    with row2[1]:
        show_chart(charts.category_bar(d, "day_type", "By day type"))
    with row2[2]:
        show_chart(charts.category_bar(d, "weekday", "By weekday"))

# ── Tab 5: Anomalies ───────────────────────────────────────────────────────────
with tabs[5]:
    if len(base_day_df) < 60:
        st.info("Select at least 60 recorded days to run Isolation Forest anomaly detection.")
    else:
        contam = st.slider("Anomaly contamination rate (%)", 0.5, 5.0, 1.0, step=0.5) / 100.0
        anom_df = cached_anomalies(base, contam)
        flagged = anom_df.loc[anom_df["anomaly"]].sort_values("anomaly_score", ascending=False)

        ac1, ac2, ac3 = st.columns(3)
        ac1.metric("Flagged days", f"{len(flagged):,}", f"{contam * 100:.1f}% target rate")
        ac2.metric("High spikes", f"{(flagged['severity'] == 'High Spike').sum():,}")
        ac3.metric("Low drops", f"{(flagged['severity'] == 'Low Drop').sum():,}")

        show_chart(charts.anomaly_scatter(anom_df))
        show_chart(charts.anomaly_score_hist(anom_df))

        st.subheader("Ranked unusual days")
        tbl = flagged.reset_index()
        tbl["date"] = tbl["date"].dt.date
        st.dataframe(
            tbl[["date", "severity", "total", "month_median", "pct_vs_month_median", "anomaly_score"]],
            width="stretch",
            hide_index=True,
        )
        st.download_button(
            "Download flagged anomalies (CSV)",
            tbl.to_csv(index=False),
            "anomalies.csv",
            "text/csv",
        )

# ── Tab 6: Forecast ────────────────────────────────────────────────────────────
with tabs[6]:
    st.subheader("HistGradientBoosting daily forecast & backtest (full dataset)")
    fc1, fc2 = st.columns(2)
    test_days = fc1.selectbox("Backtest window (days)", [90, 180, 365], index=2)
    horizon_days = fc2.selectbox("Forward forecast horizon (days)", [14, 30, 60], index=1)

    if st.button("Run backtest & generate forward forecast", type="primary"):
        if len(core.daily(all_data)) < 400:
            st.warning("At least ~400 days of history are required for a year-ahead seasonal lag backtest.")
        else:
            out, score, fut = cached_forecast(all_data, test_days, horizon_days)
            score_df = pd.DataFrame(score).T
            score_df.index = [
                "HistGradientBoosting (Model)",
                "Same day last year (Naive)",
                "28-day rolling lag baseline",
            ]
            st.dataframe(score_df, width="stretch")

            show_chart(charts.forecast_backtest_chart(out))
            show_chart(charts.residual_chart(out))

            st.subheader(f"Next {horizon_days}-day forward forecast")
            show_chart(charts.forward_forecast_chart(core.daily(all_data), fut))
            fut_disp = fut.copy()
            fut_disp["date"] = fut_disp["date"].dt.date
            st.dataframe(fut_disp, width="stretch", hide_index=True)
            st.download_button(
                "Download forward forecast (CSV)",
                fut_disp.to_csv(index=False),
                "forward_forecast.csv",
                "text/csv",
            )
            st.caption(
                "Forecast uncertainty band uses empirical P10–P90 residual quantiles from the backtest. "
                "Weather, events, and schedule changes are not modeled; use alongside operational judgement."
            )
    else:
        st.info("Click **Run backtest & generate forward forecast** to evaluate model accuracy vs seasonal baselines.")

# ── Tab 7: Data & Methods ──────────────────────────────────────────────────────
with tabs[7]:
    st.subheader("Data quality audit")
    q1, q2, q3, q4 = st.columns(4)
    q1.metric("Raw rows", f"{audit['raw_rows']:,}")
    q2.metric("Clean rows", f"{audit['clean_rows']:,}")
    q3.metric("Duplicates dropped", f"{audit['duplicate_rows']:,}")
    q4.metric("Invalid / negative dropped", f"{audit['invalid_rows'] + audit['negative_rows']:,}")

    q5, q6, q7, q8 = st.columns(4)
    q5.metric("15-min slot coverage", f"{audit['coverage_pct']}%")
    q6.metric("Off-grid timestamps", f"{audit['off_grid_timestamps']:,}")
    q7.metric("Longest gap", f"{audit['longest_gap_hours']} h")
    q8.metric("In-memory footprint", f"{audit['memory_mb']} MB")

    st.subheader(f"Filtered records preview ({len(d):,} rows, showing first 1,000)")
    st.dataframe(d.head(1000), width="stretch", hide_index=True)

    dl1, dl2, dl3 = st.columns(3)
    dl1.download_button("Download daily totals (CSV)", day_df.to_csv(), "daily_totals.csv", "text/csv")
    dl2.download_button("Download weekly totals (CSV)", core.weekly(d).to_csv(), "weekly_totals.csv", "text/csv")
    dl3.download_button(
        "Download hourly profile (CSV)",
        core.hourly_profile(base).to_csv(index=False),
        "hourly_profile.csv",
        "text/csv",
    )

    st.markdown(
        """
        ### Metric Definitions & Methodology
        - **Interval alignment:** Source timestamps mark the interval *end*; each row is shifted back 15 minutes to `interval_start`.
        - **Total activity:** `sales_count + redemption_count`.
        - **Net flow:** `sales_count − redemption_count` (positive when ticket purchases outpace redemptions).
        - **Redemption pressure:** `redemption_count / (sales_count + 1)`.
        - **Operational Load Index (OLI):** `total / P99 × 100`, capped at `100` (relative to the loaded dataset's 99th percentile).
        - **Sustained runs:** Time-contiguous 15-minute intervals meeting the threshold for at least the configured duration; missing timestamps break a run.
        - **Anomalies:** `IsolationForest` on `[log1p(total), month, dayofweek]`, labeled *High Spike* or *Low Drop* relative to the same-month median.
        - **Forecast:** `HistGradientBoostingRegressor` using cyclical day-of-year (`sin`/`cos`), weekday, month, linear trend, `lag364`, and `rolling28_lag364`, evaluated chronologically against seasonal naive and 28-day lag baselines.
        - **Key limitation:** Ticket counts do not measure vessel capacity, actual passenger boardings, weather, or scheduled service changes.
        """
    )
