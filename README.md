# Retail Demand Forecast

Produce 14-day unit-demand forecasts for a multi-product retailer. The forecast provides a median estimate for planning and a calibrated uncertainty range for identifying products that need closer inventory review.

## Backtest

Six rolling forecast origins evaluate 12 product series over non-overlapping 14-day periods. All 1,008 observations are simulated.

| Metric | Result |
|---|---:|
| Median forecast WAPE | 14.09% |
| Seasonal-naïve WAPE | 22.77% |
| Aggregate forecast bias | −1.23% |
| Empirical P10–P90 interval coverage | 79.27% |
| Average interval width | 18.93 units |

[Full metrics by origin and horizon](examples/metrics.json)

## Forecast design

```mermaid
flowchart LR
    A[Sales history and promotion schedule] --> B[Features available at forecast origin]
    B --> C[Direct horizon quantile models]
    C --> D[Recent closed windows for interval calibration]
    D --> E[14-day forecasts and rolling backtest]
```

The model trains three gradient-boosted trees across horizons using trailing sales, the future weekday, and scheduled promotions. A seasonal-naïve comparison repeats the most recent observation for the target weekday. At each origin, training ends before two closed calibration windows. Calibration uses the outward error of the estimated lower and upper quantiles to widen the band. The reported coverage is empirical because adjacent retail observations are dependent.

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

The [GitHub Actions template](ci/checks.yml) runs Ruff, pytest, and the demo on Python 3.14. GitHub activates it when it is committed at `.github/workflows/checks.yml`.
