"""CLI analytics summary report for Jack Layton Terminal ferry ticket data."""

from __future__ import annotations

import json
import sys
import time

from src import core


def main(csv_path: str = "data/tickets.csv") -> None:
    t0 = time.perf_counter()
    d, audit = core.load_with_audit(csv_path)
    load_s = time.perf_counter() - t0

    hi = float(d["total"].quantile(0.95))
    lo = float(d["total"].quantile(0.25))
    day = core.daily(d)
    stats = core.statistical_summary(d)
    ext = core.extended_kpis(d)
    k = core.kpis(d, hi, lo)

    print("=" * 68)
    print("FERRY TICKET ACTIVITY ANALYTICS REPORT")
    print("=" * 68)
    print(f"Loaded {audit['clean_rows']:,} intervals in {load_s:.2f}s ({audit['memory_mb']} MB RAM)")
    print(f"Span: {audit['start_date']} -> {audit['end_date']} | Coverage: {audit['coverage_pct']}% | Longest gap: {audit['longest_gap_hours']}h")
    print(f"Dropped: {audit['duplicate_rows']} dupes, {audit['invalid_rows']} invalid, {audit['negative_rows']} negative, {audit['off_grid_timestamps']} off-grid")

    print("\n--- Headline KPIs ---")
    for name, val in k.items():
        print(f"  {name:<38} {val:,}")

    print("\n--- Extended Metrics ---")
    for name, val in ext.items():
        print(f"  {name:<38} {val}")

    print("\n--- Statistical Summary ---")
    print(json.dumps(stats, indent=2))

    print("\n--- Top 5 Sustained High-Activity Runs (>= P95) ---")
    print(core.runs(d, d["total"] >= hi, min_len=4).head(5).to_string(index=False))

    print("\n--- Top 5 Longest Data Gaps ---")
    print(core.data_gaps(d, min_intervals=4).head(5).to_string(index=False))

    print("\n--- Top 5 Busiest Days ---")
    print(day.nlargest(5, "total")[["total", "sales_count", "redemption_count", "peak_interval"]].to_string())

    print("\n--- Forecast Backtest (365 days) ---")
    _, score = core.forecast(d, test_days=365)
    print(json.dumps(score, indent=2))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "data/tickets.csv")
