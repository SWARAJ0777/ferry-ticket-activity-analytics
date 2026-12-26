# Ferry Ticket Activity Analytics

Interactive **Streamlit + Plotly + scikit-learn** analytics dashboard for **Jack Layton Terminal** ferry ticket sales and redemptions (May 2015 – Dec 2025, 261K+ 15-minute intervals).

> **Important:** Ticket counts measure sales and redemption activity — *not* vessel occupancy or passenger capacity utilisation. Alerts and anomaly flags are statistical indicators, not confirmed incidents.

## Features
- **Optimized data engine (`src/core.py`)** — Automatic column normalization, deduplication, invalid/negative row filtering, integer/float32 downcasting, data-quality audit metrics, and explicit unrecorded-gap tracking.
- **8-tab interactive dashboard (`app.py` + `src/charts.py`)**:
  - **Overview** — Headline KPI cards, secondary operational snapshot, annual sales vs redemptions, 30-day rolling trend, top 10 busiest days, and auto-generated executive takeaways.
  - **Timeline** — Daily / Weekly / Hourly / 15-minute views, Total / Sales & Redemptions / Net Flow selector, ±1 SD volatility band, and multi-year **YoY overlay**.
  - **Congestion** — Weekday × Hour **Operational Load Index (OLI)** heatmap, Weekday vs Weekend hourly demand profile (P50 & P90), extreme spike inspector, and downloadable sustained high-activity runs.
  - **Low Activity** — Low-activity % heatmap, sustained low runs, and **unrecorded data gaps** table (never conflating missing timestamps with idle service).
  - **Seasons & Time** — Year × Season chart, Month × Weekday heatmap, seasonal swing alerts, **Mann-Whitney U test** with rank-biserial effect size, and period/weekday breakdowns.
  - **Anomalies** — Configurable **Isolation Forest** detector classifying unusual days as *High Spike* vs *Low Drop*, score histogram, ranked table, and CSV export.
  - **Forecast** — **HistGradientBoostingRegressor** chronological backtest (`90`/`180`/`365` days) vs seasonal naive & 28-day rolling lag baselines (`MAE`, `RMSE`, `sMAPE %`, `R2`), residual analysis, and **forward daily forecast** (`14`/`30`/`60` days) with empirical P10–P90 uncertainty bands.
  - **Data & Methods** — Data quality audit metrics, record preview, CSV exports (daily, weekly, hourly profile), and full methodology notes.
- **CLI summary script (`analyze.py`)** — Generates a formatted performance & analytics report directly from the CSV.
- **Automated tests (`tests/test_core.py`)** — Unit tests covering cleaning, auditing, run/gap detection, KPIs, statistical testing, anomalies, and forecasting.

## Quick Start
```bash
pip install -r requirements.txt
streamlit run app.py
```

Place your CSV at `data/tickets.csv` (ignored by git) or upload it directly in the Streamlit sidebar. Expected columns: `Timestamp`, `Sales Count`, `Redemption Count`.

### Run CLI Report & Tests
```bash
python analyze.py
python -m pytest -v
```

## Project Structure
```text
├── app.py                  # Streamlit dashboard UI & caching
├── analyze.py              # CLI summary report
├── src/
│   ├── core.py             # Data engine, stats, anomaly detection & ML forecasting
│   └── charts.py           # Reusable Plotly chart builders & maritime theme
├── tests/
│   └── test_core.py        # Pytest test suite
├── reports/
│   ├── findings.md         # Verified analytical findings & methodology
│   └── research_paper.md   # Full empirical research paper (2015–2025)
├── ferry-ticket-activity-analytics.mp4  # Dashboard walkthrough demo video
├── .streamlit/config.toml  # Theme configuration
└── requirements.txt
```

## Research Paper & Demo Video
- **Research Paper:** [`reports/research_paper.md`](reports/research_paper.md) — Full study covering data quality auditing, statistical testing, Isolation Forest anomaly detection, and `HistGradientBoosting` forecasting evaluation.
- **Video Demo:** [`ferry-ticket-activity-analytics.mp4`](ferry-ticket-activity-analytics.mp4)

## Deploy to Streamlit Community Cloud
1. Go to [share.streamlit.io](https://share.streamlit.io) and select this repository.
2. Set the main file path to `app.py`.
3. Upload `tickets.csv` in the app sidebar when opened (or commit `data/tickets.csv` only if you have permission to publish it).

## Key Verified Findings (May 2015 – Dec 2025)
See [`reports/findings.md`](reports/findings.md) for full details.
- **261,538** 15-minute intervals across **3,882** days (~70% slot coverage; gaps left unfilled).
- **12.97M** tickets sold, **12.79M** redeemed.
- Strong seasonality: **Summer** averages 16,148/day vs **Winter** 1,034/day.
- Weekends average **9,704/day** vs **5,409/day** on weekdays (Mann-Whitney p < 0.001, indicative due to autocorrelation).
