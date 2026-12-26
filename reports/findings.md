# Findings (May 2015 to 21 Dec 2025)
- 261,538 intervals on 3,882 days; 12.97M tickets sold, 12.79M redeemed. About 70% of 15-minute slots in the span have records; gaps are left unfilled.
- Mean daily activity (sales + redemptions): summer 16,148; autumn 5,100; spring 3,539; winter 1,034.
- Weekend days average 9,704 against 5,409 on weekdays (medians 3,152 and 2,111; Mann-Whitney p < 0.001; daily values are autocorrelated, so treat p as indicative).
- Interval volume is highest from 11:00 to 14:00. The high threshold (95th percentile) is 494 per interval; low (25th percentile) is 7.
- Longest high run: 1 July 2018, 9.75 hours. Busiest day: 1 August 2016, 49,496.
- 2020 (2,025 per day), 2017 (3,784) and 2021 (4,285) are well below other years. The data does not show why.
- Forecast backtest (last 365 days, one year ahead): model MAE 2,423, RMSE 4,088; same day last year MAE 2,815, RMSE 4,871. Errors are large relative to typical days, so do not use it alone for scheduling.

## Recommendations
- Plan peak resources around summer late mornings to afternoons, weekends and holidays.
- Review low periods against timetables and service obligations before changing anything.

## Limitations and data needed
Ticket counts are not boardings or occupancy. Vessel capacity, trip-level boardings, schedules and weather are needed.

## Method
Times are interval end, shifted back 15 minutes. Exact-timestamp duplicates and negative or unparseable rows are dropped; peaks are kept. OLI = total / P99 x 100, capped at 100. Runs require contiguous intervals. Anomalies: Isolation Forest (1%) on log daily total, month and weekday. Forecast: gradient boosting on calendar features and a 364-day lag, split chronologically.
