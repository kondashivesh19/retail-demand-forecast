import numpy as np

from forecast import examples, fit, predict, score, simulate


def test_features_are_invariant_to_unobserved_sales():
    demand = simulate(days=84, series_count=2)
    mutated = demand.copy()
    mutated.loc[mutated.day > 50, "units"] = 99999
    before = examples(demand).query("origin == 50").drop(columns="actual")
    after = examples(mutated).query("origin == 50").drop(columns="actual")
    assert before.equals(after)


def test_forecast_outputs_ordered_intervals():
    rows = examples(simulate(days=96, series_count=3))
    cutoff = 75
    result = predict(fit(rows.loc[rows.target_day <= cutoff]), rows.loc[rows.origin == cutoff])
    assert len(result) == 42
    assert np.all((result.p10 >= 0) & (result.p10 <= result.p50) & (result.p50 <= result.p90))
    assert 0 <= score(result)["interval_coverage"] <= 1


def test_future_schedule_produces_all_horizons():
    from forecast import forecast_as_of

    schedule = simulate(days=85, series_count=2)
    schedule.loc[schedule.day > 70, "units"] = np.nan
    result = forecast_as_of(schedule, origin=70)
    assert result.groupby("series").size().tolist() == [14, 14]
    assert result.target_day.min() == 71
    assert result.target_day.max() == 84
