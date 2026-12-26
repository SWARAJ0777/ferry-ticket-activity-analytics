"""Core analytics engine for Jack Layton Terminal ferry ticket activity.

Provides memory-efficient loading with data-quality auditing, vectorized
feature engineering, contiguous run and gap detection, statistical testing,
Isolation Forest anomaly detection, and gradient-boosted forecasting.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu
from sklearn.ensemble import HistGradientBoostingRegressor, IsolationForest

SEASON: dict[int, str] = {
    12: "Winter",
    1: "Winter",
    2: "Winter",
    3: "Spring",
    4: "Spring",
    5: "Spring",
    6: "Summer",
    7: "Summer",
    8: "Summer",
    9: "Autumn",
    10: "Autumn",
    11: "Autumn",
}

WEEKDAY_ORDER: list[str] = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]

SEASON_ORDER: list[str] = ["Spring", "Summer", "Autumn", "Winter"]
PERIOD_ORDER: list[str] = ["Morning", "Afternoon", "Evening", "Night"]
INTERVAL = pd.Timedelta("15min")
REQUIRED_COLS = {"timestamp", "sales_count", "redemption_count"}


def _normalise_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return df


def load_with_audit(src) -> tuple[pd.DataFrame, dict]:
    """Load ticket CSV, clean records, engineer features, and return audit stats."""
    raw = pd.read_csv(src)
    raw = _normalise_columns(raw)
    raw_rows = int(len(raw))

    keep_cols = ["timestamp", "sales_count", "redemption_count"]
    d = raw[keep_cols].copy()
    d["timestamp"] = pd.to_datetime(d["timestamp"], errors="coerce")
    for col in ("sales_count", "redemption_count"):
        d[col] = pd.to_numeric(d[col], errors="coerce")

    invalid_rows = int(d[keep_cols].isna().any(axis=1).sum())
    d = d.dropna(subset=keep_cols)

    neg_mask = (d["sales_count"] < 0) | (d["redemption_count"] < 0)
    negative_rows = int(neg_mask.sum())
    d = d.loc[~neg_mask]

    before_dedup = len(d)
    d = d.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
    duplicate_rows = int(before_dedup - len(d))

    # Downcast counts when integral to minimize memory footprint
    for col in ("sales_count", "redemption_count"):
        if (d[col] % 1 == 0).all() and d[col].max() < np.iinfo(np.int32).max:
            d[col] = d[col].astype(np.int32)
        else:
            d[col] = d[col].astype(np.float32)

    d = features(d)

    if len(d):
        span_slots = int((d["timestamp"].max() - d["timestamp"].min()) // INTERVAL) + 1
        off_grid = int((d["timestamp"].dt.minute % 15 != 0).sum())
        coverage_pct = round(len(d) / max(span_slots, 1) * 100, 1)
        start_date = str(d["date"].min().date())
        end_date = str(d["date"].max().date())
        recorded_days = int(d["date"].nunique())
        gaps = data_gaps(d, min_intervals=4)
        longest_gap_hours = round(float(gaps["hours"].max()), 1) if len(gaps) else 0.0
    else:
        span_slots = off_grid = recorded_days = 0
        coverage_pct = longest_gap_hours = 0.0
        start_date = end_date = "N/A"

    audit = {
        "raw_rows": raw_rows,
        "clean_rows": int(len(d)),
        "invalid_rows": invalid_rows,
        "negative_rows": negative_rows,
        "duplicate_rows": duplicate_rows,
        "off_grid_timestamps": off_grid,
        "expected_slots": span_slots,
        "coverage_pct": coverage_pct,
        "recorded_days": recorded_days,
        "start_date": start_date,
        "end_date": end_date,
        "longest_gap_hours": longest_gap_hours,
        "memory_mb": round(float(d.memory_usage(deep=True).sum()) / (1024 * 1024), 2),
    }
    return d, audit


def load(src) -> pd.DataFrame:
    """Load, clean, and enrich ticket CSV data."""
    df, _ = load_with_audit(src)
    return df


def features(d: pd.DataFrame) -> pd.DataFrame:
    """Add calendar, demand, pressure, and Operational Load Index features.

    Timestamps represent interval END times and are shifted back 15 minutes
    to obtain the true interval start time.
    """
    d = d.copy()
    start = d["timestamp"] - INTERVAL
    d["interval_start"] = start
    d["date"] = start.dt.normalize()
    d["year"] = start.dt.year.astype(np.int16)
    d["month"] = start.dt.month.astype(np.int8)
    d["hour"] = start.dt.hour.astype(np.int8)
    d["weekday_num"] = start.dt.dayofweek.astype(np.int8)
    d["weekday"] = start.dt.day_name()
    d["day_type"] = np.where(d["weekday_num"] >= 5, "Weekend", "Weekday")
    d["season"] = d["month"].map(SEASON)
    d["period"] = (
        pd.cut(
            d["hour"],
            [-1, 5, 11, 16, 20, 23],
            labels=["Night", "Morning", "Afternoon", "Evening", "Night "],
        )
        .astype(str)
        .str.strip()
    )
    d["total"] = (d["sales_count"] + d["redemption_count"]).astype(
        np.int32 if pd.api.types.is_integer_dtype(d["sales_count"]) else np.float32
    )
    d["net_flow"] = (d["sales_count"] - d["redemption_count"]).astype(
        np.int32 if pd.api.types.is_integer_dtype(d["sales_count"]) else np.float32
    )
    d["pressure"] = (d["redemption_count"] / (d["sales_count"] + 1)).astype(np.float32)
    p99 = max(float(d["total"].quantile(0.99)), 1.0) if len(d) else 1.0
    d["oli"] = ((d["total"] / p99).clip(upper=1.0) * 100.0).astype(np.float32)
    return d


def runs(d: pd.DataFrame, mask: pd.Series, min_len: int = 4) -> pd.DataFrame:
    """Detect time-contiguous runs of flagged 15-minute intervals."""
    m = d.loc[mask, ["timestamp", "total"]]
    if m.empty:
        return pd.DataFrame(
            columns=["start", "end", "intervals", "hours", "tickets", "peak_interval", "avg_interval"]
        )
    group_id = (m["timestamp"].diff() != INTERVAL).cumsum()
    r = m.groupby(group_id).agg(
        start=("timestamp", "first"),
        end=("timestamp", "last"),
        intervals=("total", "size"),
        tickets=("total", "sum"),
        peak_interval=("total", "max"),
        avg_interval=("total", "mean"),
    )
    r["start"] = r["start"] - INTERVAL
    r["hours"] = (r["intervals"] / 4.0).round(2)
    r["avg_interval"] = r["avg_interval"].round(1)
    r = r.loc[r["intervals"] >= min_len].sort_values(
        ["intervals", "tickets"], ascending=[False, False]
    )
    return r[["start", "end", "intervals", "hours", "tickets", "peak_interval", "avg_interval"]].reset_index(drop=True)


def data_gaps(d: pd.DataFrame, min_intervals: int = 4) -> pd.DataFrame:
    """Identify missing timestamp gaps lasting at least `min_intervals` (15-min slots)."""
    if len(d) < 2:
        return pd.DataFrame(columns=["gap_start", "gap_end", "missing_intervals", "hours"])
    ts = d["timestamp"].sort_values().reset_index(drop=True)
    diff = ts.diff()
    gap_mask = diff > INTERVAL
    if not gap_mask.any():
        return pd.DataFrame(columns=["gap_start", "gap_end", "missing_intervals", "hours"])
    missing = (diff[gap_mask] // INTERVAL) - 1
    out = pd.DataFrame(
        {
            "gap_start": ts.shift(1)[gap_mask].values,
            "gap_end": (ts[gap_mask] - INTERVAL).values,
            "missing_intervals": missing.astype(int).values,
        }
    )
    out["hours"] = (out["missing_intervals"] / 4.0).round(2)
    return (
        out.loc[out["missing_intervals"] >= min_intervals]
        .sort_values("missing_intervals", ascending=False)
        .reset_index(drop=True)
    )


def daily(d: pd.DataFrame) -> pd.DataFrame:
    """Aggregate 15-minute intervals to daily totals and intensity metrics."""
    if d.empty:
        return pd.DataFrame(
            columns=["sales_count", "redemption_count", "total", "net_flow", "intervals", "mean_oli", "peak_interval"]
        )
    return d.groupby("date").agg(
        sales_count=("sales_count", "sum"),
        redemption_count=("redemption_count", "sum"),
        total=("total", "sum"),
        net_flow=("net_flow", "sum"),
        intervals=("total", "size"),
        mean_oli=("oli", "mean"),
        peak_interval=("total", "max"),
    )


def weekly(d: pd.DataFrame) -> pd.DataFrame:
    """Aggregate ticket activity by ISO week start."""
    day = daily(d)
    if day.empty:
        return day
    return day[["sales_count", "redemption_count", "total", "net_flow", "intervals"]].resample("W-MON").sum()


def kpis(d: pd.DataFrame, high: float, low: float) -> dict:
    """Return the 8 headline KPIs for the filtered slice."""
    day = daily(d)
    total_sum = float(d["total"].sum())
    return {
        "Tickets sold": int(d["sales_count"].sum()),
        "Tickets redeemed": int(d["redemption_count"].sum()),
        "Average daily activity": round(float(day["total"].mean())) if len(day) else 0,
        "Congestion pressure index (mean OLI)": round(float(d["oli"].mean()), 1) if len(d) else 0.0,
        "High-activity intervals %": round(float((d["total"] >= high).mean()) * 100, 1) if len(d) else 0.0,
        "Low-activity intervals %": round(float((d["total"] <= low).mean()) * 100, 1) if len(d) else 0.0,
        "Weekend activity %": round(
            float(d.loc[d["day_type"] == "Weekend", "total"].sum()) / max(total_sum, 1.0) * 100, 1
        ),
        "Daily variability (CV)": round(float(day["total"].std() / day["total"].mean()), 2)
        if len(day) > 1 and day["total"].mean() > 0
        else 0.0,
    }


def extended_kpis(d: pd.DataFrame) -> dict:
    """Return secondary operational metrics for executive summaries."""
    day = daily(d)
    if d.empty or day.empty:
        return {}
    busiest_date = day["total"].idxmax()
    peak_idx = d["total"].idxmax()
    sold = float(d["sales_count"].sum())
    redeemed = float(d["redemption_count"].sum())
    return {
        "recorded_days": int(len(day)),
        "median_daily": round(float(day["total"].median())),
        "busiest_day": str(busiest_date.date()),
        "busiest_day_total": int(day.loc[busiest_date, "total"]),
        "peak_interval_time": str(d.loc[peak_idx, "interval_start"]),
        "peak_interval_total": int(d.loc[peak_idx, "total"]),
        "p95_interval": round(float(d["total"].quantile(0.95))),
        "p99_interval": round(float(d["total"].quantile(0.99))),
        "redemption_sales_ratio": round(redeemed / max(sold, 1.0), 3),
        "busiest_hour": int(d.groupby("hour")["total"].mean().idxmax()),
    }


def hourly_profile(d: pd.DataFrame) -> pd.DataFrame:
    """Return hourly demand profile (mean, P50, P90) split by weekday vs weekend."""
    if d.empty:
        return pd.DataFrame(columns=["day_type", "hour", "mean", "p50", "p90"])
    g = d.groupby(["day_type", "hour"])["total"].agg(
        mean="mean",
        p50="median",
        p90=lambda s: float(np.quantile(s, 0.90)),
    )
    return g.reset_index()


def statistical_summary(d: pd.DataFrame) -> dict:
    """Compute weekend vs weekday Mann-Whitney U test, effect size, and seasonal ratio."""
    day = daily(d)
    if len(day) < 4:
        return {"valid": False}
    is_wknd = day.index.dayofweek >= 5
    wknd = day.loc[is_wknd, "total"]
    wkdy = day.loc[~is_wknd, "total"]
    result: dict = {"valid": True}

    if len(wknd) >= 2 and len(wkdy) >= 2:
        stat = mannwhitneyu(wknd, wkdy, alternative="two-sided")
        n1, n2 = len(wknd), len(wkdy)
        # Rank-biserial correlation: +1 means weekend always higher, -1 weekday always higher
        effect = (2.0 * stat.statistic) / (n1 * n2) - 1.0
        result.update(
            {
                "has_weekend_test": True,
                "mw_u": float(stat.statistic),
                "mw_p": float(stat.pvalue),
                "rank_biserial": round(float(effect), 3),
                "weekend_mean": round(float(wknd.mean())),
                "weekday_mean": round(float(wkdy.mean())),
                "weekend_median": round(float(wknd.median())),
                "weekday_median": round(float(wkdy.median())),
                "weekend_to_weekday_ratio": round(float(wknd.mean() / max(wkdy.mean(), 1.0)), 2),
                "weekend_days": int(n1),
                "weekday_days": int(n2),
            }
        )
    else:
        result["has_weekend_test"] = False

    seasonal = (
        d.groupby(["season", "date"])["total"]
        .sum()
        .groupby("season")
        .mean()
        .reindex([s for s in SEASON_ORDER if s in d["season"].unique()])
    )
    if len(seasonal) > 1 and seasonal.min() > 0:
        result.update(
            {
                "seasonal_means": {k: round(float(v)) for k, v in seasonal.items()},
                "peak_season": str(seasonal.idxmax()),
                "lowest_season": str(seasonal.idxmin()),
                "seasonal_ratio": round(float(seasonal.max() / seasonal.min()), 2),
            }
        )
    else:
        result["seasonal_means"] = {k: round(float(v)) for k, v in seasonal.items()}
        result["seasonal_ratio"] = None
    return result


def anomalies(d: pd.DataFrame, contamination: float = 0.01) -> pd.DataFrame:
    """Flag unusual days using Isolation Forest and classify spike vs drop direction."""
    day = daily(d).copy()
    if day.empty:
        return day
    x = np.column_stack([np.log1p(day["total"].clip(lower=0)), day.index.month, day.index.dayofweek])
    clf = IsolationForest(contamination=contamination, random_state=0)
    preds = clf.fit_predict(x)
    day["anomaly"] = preds == -1
    day["anomaly_score"] = (-clf.decision_function(x)).round(4)

    month_median = day.groupby(day.index.month)["total"].transform("median")
    day["month_median"] = month_median.round(0)
    day["pct_vs_month_median"] = (
        (day["total"] - month_median) / month_median.clip(lower=1.0) * 100.0
    ).round(1)
    day["severity"] = np.where(
        ~day["anomaly"],
        "Normal",
        np.where(day["total"] >= month_median, "High Spike", "Low Drop"),
    )
    return day


def _build_forecast_features(s: pd.Series) -> pd.DataFrame:
    doy = s.index.dayofyear.to_numpy()
    return pd.DataFrame(
        {
            "doy": doy,
            "doy_sin": np.sin(2 * np.pi * doy / 365.25),
            "doy_cos": np.cos(2 * np.pi * doy / 365.25),
            "dow": s.index.dayofweek,
            "is_weekend": (s.index.dayofweek >= 5).astype(int),
            "month": s.index.month,
            "t": np.arange(len(s)),
            "lag364": s.shift(364),
            "rolling28_lag364": s.shift(364).rolling(28, min_periods=7).mean(),
        },
        index=s.index,
    )


def _score_series(actual: pd.Series, pred: pd.Series) -> dict:
    err = pred - actual
    mae = float(err.abs().mean())
    rmse = float(np.sqrt((err**2).mean()))
    denom = actual.abs() + pred.abs()
    valid = denom > 0
    smape = float((2.0 * err[valid].abs() / denom[valid]).mean() * 100.0) if valid.any() else 0.0
    ss_res = float((err**2).sum())
    ss_tot = float(((actual - actual.mean()) ** 2).sum())
    r2 = round(1.0 - ss_res / ss_tot, 3) if ss_tot > 0 else 0.0
    return {
        "MAE": round(mae),
        "RMSE": round(rmse),
        "sMAPE %": round(smape, 1),
        "R2": r2,
    }


def forecast(d: pd.DataFrame, test_days: int = 365) -> tuple[pd.DataFrame, dict]:
    """Run chronological forecast backtest vs seasonal naive and rolling baselines."""
    s = daily(d)["total"].asfreq("D")  # unrecorded days remain NaN
    x = _build_forecast_features(s)
    ok = s.notna()
    test_days = min(test_days, max(len(s) - 365, 30))
    cut = s.index[-test_days]
    tr = ok & (s.index < cut)
    te = ok & (s.index >= cut) & x["lag364"].notna()

    model = HistGradientBoostingRegressor(
        random_state=0,
        max_iter=200,
        learning_rate=0.05,
        max_depth=6,
        min_samples_leaf=20,
    )
    model.fit(x.loc[tr], s.loc[tr])
    preds = np.clip(model.predict(x.loc[te]), 0.0, None)

    out = pd.DataFrame(
        {
            "actual": s.loc[te],
            "model": preds,
            "same_day_last_year": x.loc[te, "lag364"],
            "rolling_28_baseline": x.loc[te, "rolling28_lag364"].fillna(x.loc[te, "lag364"]),
        }
    )
    out["residual"] = out["actual"] - out["model"]
    score = {
        key: _score_series(out["actual"], out[key])
        for key in ("model", "same_day_last_year", "rolling_28_baseline")
    }
    return out, score


def forward_forecast(
    d: pd.DataFrame, horizon_days: int = 30, residuals: pd.Series | None = None
) -> pd.DataFrame:
    """Forecast the next `horizon_days` calendar days with empirical P10/P90 bands."""
    s = daily(d)["total"].asfreq("D")
    last_date = s.index.max()
    future_idx = pd.date_range(last_date + pd.Timedelta("1D"), periods=horizon_days, freq="D")
    combined = pd.concat([s, pd.Series(np.nan, index=future_idx)])
    x_all = _build_forecast_features(combined)

    train_mask = combined.notna()
    model = HistGradientBoostingRegressor(
        random_state=0,
        max_iter=200,
        learning_rate=0.05,
        max_depth=6,
        min_samples_leaf=20,
    )
    model.fit(x_all.loc[train_mask], combined.loc[train_mask])
    x_fut = x_all.loc[future_idx]
    preds = np.clip(model.predict(x_fut), 0.0, None)

    if residuals is not None and len(residuals) >= 10:
        q10 = float(np.quantile(residuals, 0.10))
        q90 = float(np.quantile(residuals, 0.90))
    else:
        spread = float(s.dropna().tail(365).std()) * 0.6 if len(s.dropna()) else 0.0
        q10, q90 = -spread, spread

    return pd.DataFrame(
        {
            "date": future_idx,
            "predicted": np.round(preds),
            "lower_p10": np.round(np.clip(preds + q10, 0.0, None)),
            "upper_p90": np.round(np.clip(preds + q90, 0.0, None)),
            "same_day_last_year": x_fut["lag364"].values,
        }
    )
