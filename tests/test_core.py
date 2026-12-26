import io

import numpy as np
import pandas as pd
import pytest

from src import core

SAMPLE_CSV = (
    "Timestamp,Sales Count,Redemption Count\n"
    "2025-07-05T10:15:00,3,1\n"
    "2025-07-05T10:30:00,4,2\n"
    "2025-07-05T10:30:00,4,2\n"
    "2025-07-05T11:15:00,9,9\n"
    "2025-07-05T11:30:00,-1,0\n"
    "2025-07-05T12:30:00,5,5\n"
)


def _synthetic_history(days: int = 450) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    dates = pd.date_range("2024-01-01 10:15:00", periods=days, freq="D")
    base = 100 + 60 * np.sin(2 * np.pi * dates.dayofyear / 365.25)
    weekend_boost = np.where(dates.dayofweek >= 5, 45, 0)
    sales = np.clip((base + weekend_boost + rng.normal(0, 10, days)).round(), 0, None).astype(int)
    red = np.clip((sales * 0.9 + rng.normal(0, 5, days)).round(), 0, None).astype(int)
    df = pd.DataFrame({"timestamp": dates, "sales_count": sales, "redemption_count": red})
    return core.features(df)


def test_pipeline_and_audit():
    d, audit = core.load_with_audit(io.StringIO(SAMPLE_CSV))
    assert audit["raw_rows"] == 6
    assert audit["clean_rows"] == 4
    assert audit["duplicate_rows"] == 1
    assert audit["negative_rows"] == 1
    assert audit["invalid_rows"] == 0
    assert list(d["total"]) == [4, 6, 18, 10]
    assert list(d["net_flow"]) == [2, 2, 0, 0]
    assert np.isclose(d["pressure"].iloc[0], 0.25)
    assert core.kpis(d, 18, 4)["Weekend activity %"] == 100.0


def test_runs_and_data_gaps():
    d = core.load(io.StringIO(SAMPLE_CSV))
    hi_runs = core.runs(d, d["total"] > 0, min_len=2)
    assert list(hi_runs["intervals"]) == [2]
    assert hi_runs.loc[0, "tickets"] == 10
    assert hi_runs.loc[0, "hours"] == 0.5

    gaps = core.data_gaps(d, min_intervals=2)
    assert len(gaps) == 2
    assert list(gaps["missing_intervals"]) == [4, 2]


def test_bad_columns_raises():
    with pytest.raises(ValueError, match="Missing columns"):
        core.load(io.StringIO("a,b\n1,2\n"))


def test_extended_kpis_profile_and_stats():
    d = _synthetic_history(120)
    ext = core.extended_kpis(d)
    assert ext["recorded_days"] == 120
    assert ext["busiest_day_total"] > 0

    prof = core.hourly_profile(d)
    assert set(prof["day_type"]) == {"Weekday", "Weekend"}
    assert {"mean", "p50", "p90"}.issubset(prof.columns)

    stats = core.statistical_summary(d)
    assert stats["valid"] and stats["has_weekend_test"]
    assert stats["weekend_mean"] > stats["weekday_mean"]
    assert stats["mw_p"] < 0.05


def test_anomalies_classifies_severity():
    d = _synthetic_history(180)
    anom = core.anomalies(d, contamination=0.05)
    assert {"anomaly", "anomaly_score", "severity", "pct_vs_month_median"}.issubset(anom.columns)
    assert anom["anomaly"].sum() > 0
    assert set(anom["severity"]).issubset({"Normal", "High Spike", "Low Drop"})


def test_forecast_and_forward():
    d = _synthetic_history(450)
    out, score = core.forecast(d, test_days=60)
    assert not out.empty
    assert set(score.keys()) == {"model", "same_day_last_year", "rolling_28_baseline"}
    assert {"MAE", "RMSE", "sMAPE %", "R2"}.issubset(score["model"].keys())

    fut = core.forward_forecast(d, horizon_days=14, residuals=out["residual"])
    assert len(fut) == 14
    assert (fut["upper_p90"] >= fut["lower_p10"]).all()
