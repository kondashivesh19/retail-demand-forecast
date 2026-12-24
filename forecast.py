"""Train and backtest direct, multi-horizon retail demand forecasts."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

HORIZON = 14
FEATURES = [
    "series",
    "horizon",
    "weekday",
    "promotion",
    "target_day",
    "last",
    "mean_7",
    "mean_28",
    "seasonal",
]


def simulate(days=365, series_count=12, seed=13):
    """Simulate daily unit demand and promotions announced in advance."""
    rng = np.random.default_rng(seed)
    pieces = []
    day = np.arange(days)
    for series in range(series_count):
        promotion = rng.binomial(1, 0.13, days)
        weekday_effect = np.array([1, 0.95, 1, 1.05, 1.20, 1.35, 0.75])[day % 7]
        trend = rng.uniform(10, 50) + day * rng.uniform(-0.01, 0.08)
        rate = trend * weekday_effect * (1 + 0.45 * promotion)
        pieces.append(
            pd.DataFrame(
                {
                    "series": series,
                    "day": day,
                    "promotion": promotion,
                    "units": rng.poisson(rate),
                }
            )
        )
    return pd.concat(pieces, ignore_index=True)


def examples(demand):
    """Build examples using observations available at the end of each origin day."""
    data = demand.sort_values(["series", "day"]).copy()
    per_series = data.groupby("series")
    if data.duplicated(["series", "day"]).any() or per_series.day.diff().dropna().ne(1).any():
        raise ValueError("Each series needs exactly one row per consecutive day")
    frames = []
    for horizon in range(1, HORIZON + 1):
        target_day = data.day + horizon
        frames.append(
            pd.DataFrame(
                {
                    "series": data.series,
                    "origin": data.day,
                    "target_day": target_day,
                    "horizon": horizon,
                    "weekday": target_day % 7,
                    "promotion": per_series.promotion.shift(-horizon),
                    "last": data.units,
                    "mean_7": per_series.units.transform(lambda s: s.rolling(7).mean()),
                    "mean_28": per_series.units.transform(lambda s: s.rolling(28).mean()),
                    "seasonal": per_series.units.shift((7 - horizon % 7) % 7),
                    "actual": per_series.units.shift(-horizon),
                }
            )
        )
    return pd.concat(frames, ignore_index=True).dropna(subset=["promotion", "mean_28"])


def fit(rows):
    models = [
        HistGradientBoostingRegressor(
            loss="quantile",
            quantile=quantile,
            max_iter=110,
            max_leaf_nodes=23,
            learning_rate=0.10,
            random_state=22,
        ).fit(rows[FEATURES], rows.actual)
        for quantile in (0.10, 0.50, 0.90)
    ]
    return models


def predict(models, rows):
    quantiles = np.column_stack([model.predict(rows[FEATURES]) for model in models])
    quantiles = np.sort(np.maximum(quantiles, 0), axis=1)
    return rows.assign(p10=quantiles[:, 0], p50=quantiles[:, 1], p90=quantiles[:, 2])


def calibrated_forecast(rows, origin, evaluation):
    """Widen quantile bands using two closed validation windows before the forecast."""
    first_validation = origin - 2 * HORIZON
    training = rows.loc[rows.target_day <= first_validation]
    calibration = rows.loc[rows.origin.isin([first_validation, origin - HORIZON])]
    if training.empty or calibration.empty:
        raise ValueError("Include sufficient history for two calibration windows")
    models = fit(training)
    validation = predict(models, calibration)
    misses = np.maximum.reduce(
        [
            (validation.p10 - validation.actual).to_numpy(),
            (validation.actual - validation.p90).to_numpy(),
            np.zeros(len(validation)),
        ]
    )
    # Finite-sample rank for a nominal 80% central prediction interval.
    rank = min(len(misses), int(np.ceil((len(misses) + 1) * 0.80)))
    margin = float(np.partition(misses, rank - 1)[rank - 1])
    predicted = predict(models, evaluation)
    return predicted.assign(p10=(predicted.p10 - margin).clip(lower=0), p90=predicted.p90 + margin)


def forecast_as_of(demand, origin):
    demand = demand[["series", "day", "promotion", "units"]].copy()
    candidate = demand.day > origin
    demand.loc[candidate, "units"] = np.nan
    history = demand.loc[~candidate, "units"].to_numpy(dtype=float)
    if not len(history) or not np.isfinite(history).all() or (history < 0).any():
        raise ValueError("Historical unit counts must be complete and nonnegative")
    if not demand.promotion.isin([0, 1]).all():
        raise ValueError("Promotion must be 0 or 1 for historical and scheduled days")
    rows = examples(demand)
    prediction = rows.loc[rows.origin == origin]
    if len(prediction) != demand.series.nunique() * HORIZON:
        raise ValueError("Include sufficient history and 14 scheduled days for every series")
    return calibrated_forecast(rows, origin, prediction)[
        ["series", "origin", "target_day", "horizon", "p10", "p50", "p90"]
    ].sort_values(["series", "horizon"])


def score(rows):
    denominator = rows.actual.sum()
    if denominator <= 0:
        raise ValueError("WAPE requires positive aggregate demand")
    return {
        "rows": len(rows),
        "wape": round(float((rows.p50 - rows.actual).abs().sum() / denominator), 4),
        "seasonal_wape": round(float((rows.seasonal - rows.actual).abs().sum() / denominator), 4),
        "bias": round(float((rows.p50 - rows.actual).sum() / denominator), 4),
        "interval_coverage": round(float(rows.actual.between(rows.p10, rows.p90).mean()), 4),
        "interval_width": round(float((rows.p90 - rows.p10).mean()), 2),
    }


def run(output):
    demand = simulate()
    rows = examples(demand)
    periods = []
    for origin in range(267, 351, HORIZON):
        evaluation = rows.loc[rows.origin == origin]
        periods.append(calibrated_forecast(rows, origin, evaluation))
    backtest = pd.concat(periods, ignore_index=True)
    report = {
        "overall": score(backtest),
        "by_horizon": {
            label: score(backtest.loc[backtest.horizon.between(start, end)])
            for label, start, end in [("1–7", 1, 7), ("8–14", 8, 14)]
        },
        "by_origin": {str(origin): score(group) for origin, group in backtest.groupby("origin")},
    }
    output.mkdir(parents=True, exist_ok=True)
    backtest[
        ["series", "origin", "target_day", "horizon", "actual", "seasonal", "p10", "p50", "p90"]
    ].to_csv(output / "predictions.csv", index=False)
    schedule = demand.copy()
    schedule.loc[schedule.day > 350, "units"] = np.nan
    schedule.to_csv(output / "example_schedule.csv", index=False)
    forecast_as_of(schedule, 350).to_csv(output / "forecast.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    backtest = commands.add_parser("backtest")
    backtest.add_argument("--output", type=Path, default=Path("artifacts"))
    inference = commands.add_parser("forecast")
    inference.add_argument("schedule", type=Path)
    inference.add_argument("--origin", required=True, type=int)
    inference.add_argument("--output", type=Path, default=Path("artifacts/forecast.csv"))
    options = parser.parse_args()
    if options.command == "backtest":
        print(json.dumps(run(options.output), indent=2))
    else:
        result = forecast_as_of(pd.read_csv(options.schedule), options.origin)
        options.output.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(options.output, index=False)
        print(f"Wrote {len(result)} forecast rows to {options.output}")


if __name__ == "__main__":
    main()
