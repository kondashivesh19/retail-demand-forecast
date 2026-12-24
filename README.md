# Retail Demand Forecast

[![Checks](https://github.com/kondashivesh19/retail-demand-forecast/actions/workflows/checks.yml/badge.svg)](https://github.com/kondashivesh19/retail-demand-forecast/actions/workflows/checks.yml)

**Start here:** [backtest results](examples/metrics.json). Compare the 14-day forecast with a seasonal-naïve baseline and check interval coverage across simulated products.

## Overview

A 14-day demand forecasting pipeline for inventory planning. Given daily unit sales and known promotions, it forecasts each product's median demand and an uncertainty interval. A rolling backtest compares the model with a seasonal-naïve baseline using only information available on each forecast date.

## Architecture

```mermaid
flowchart LR
    A[Sales history and promotion schedule] --> B[Features available at forecast origin]
    B --> C[Direct horizon quantile models]
    C --> D[Recent closed windows for interval calibration]
    D --> E[14-day forecasts and rolling backtest]
```

The model fits three gradient-boosted quantile models across horizons using trailing sales, the future weekday, and scheduled promotions. A seasonal-naïve comparison repeats the most recent observation for the target weekday. At each origin, training ends before two closed calibration windows. Calibration uses the outward error of the estimated lower and upper quantiles to widen the band. The reported coverage is empirical because adjacent retail observations are dependent.

## Results

Six rolling forecast origins evaluate 12 product series over non-overlapping 14-day periods. All 1,008 observations are simulated.

| Metric | Result |
|---|---:|
| Median forecast WAPE | 14.09% |
| Seasonal-naïve WAPE | 22.77% |
| Aggregate forecast bias | −1.23% |
| Empirical P10–P90 interval coverage | 79.27% |
| Average interval width | 18.93 units |

[Full metrics by origin and horizon](examples/metrics.json)

## Use and impact

A retail planner can use the median forecast as a demand estimate and a wide interval as a signal to review inventory or promotion assumptions. On the seeded backtest, the model improved weighted absolute percentage error by **8.68 percentage points**. The exported CSV supports product- and horizon-level error review.

Sales can understate demand when an item is out of stock. This demo uses simulated demand. Applying it to store data requires stock availability and a reliable promotion calendar.

## Run

```bash
python --version  # Python 3.14
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python -m pytest -q

OMP_NUM_THREADS=2 python forecast.py backtest
OMP_NUM_THREADS=2 python forecast.py forecast artifacts/example_schedule.csv \
  --origin 350 --output artifacts/custom_forecast.csv
```

The backtest writes `metrics.json`, `predictions.csv`, `example_schedule.csv`, and a forward `forecast.csv` under `artifacts/`. For a custom schedule, provide a numeric `series` identifier, consecutive integer `day` indices starting from day zero on a consistent weekday, a binary `promotion` flag, and historical `units`. Include 14 future days per series with a known promotion schedule. Forecasting masks any unit counts after the specified origin.

The simulator has recurring weekly demand, planned promotions, and gradual trend. A live retail deployment would need observed availability and stockout data to distinguish customer demand from recorded sales.

## Continuous integration

[GitHub Actions](https://github.com/kondashivesh19/retail-demand-forecast/actions/workflows/checks.yml) installs dependencies, checks formatting and lint, runs the test suite, executes the demo, and uploads the resulting artifacts.
