"""The day-ahead price forecast B3 can plan on (`hybrid.price_forecast`): what each forecast
reads, when it exists, and that B3 uses it no earlier than that. All offline, on synthetic
series."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from hybrid import price_forecast as pf
from hybrid.baselines import b3_rolling, run_ladder
from hybrid.config import PlantConfig, RunConfig


def hourly_inputs(days: int = 40, seed: int = 0) -> pd.DataFrame:
    """A load_inputs-shaped frame of synthetic hours from 1 March 2025, Berlin time, so that
    its days include the switch to summer time."""
    start = pd.Timestamp("2025-03-01", tz="Europe/Berlin").tz_convert("UTC")
    index = pd.date_range(start, periods=24 * days, freq="1h", tz="UTC")
    rng = np.random.default_rng(seed)
    hour = index.tz_convert("Europe/Berlin").hour.to_numpy()
    solar = 40 * np.clip(np.sin(np.pi * (hour - 6) / 12), 0, None)
    wind = 30 + 15 * np.sin(np.arange(len(index)) / 40) + 3 * rng.standard_normal(len(index))
    load = 55 + 10 * np.sin(np.pi * (hour - 4) / 12)
    price = 20 + 2.0 * (load - wind - solar) + 5 * rng.standard_normal(len(index))
    return pd.DataFrame({"price": price, "load_fc_gw": load, "wind_fc_gw": wind,
                         "solar_fc_gw": solar}, index=index)


def berlin_midnight(day: str) -> pd.Timestamp:
    return pd.Timestamp(day, tz="Europe/Berlin").tz_convert("UTC")


def test_features_of_a_day_read_nothing_published_after_its_gate():
    """The features of day D read the prices up to D-1, the load forecast for D and the wind
    and solar forecasts for D-1, all published by 12:00 on D-1. Prices from D on, the load
    forecast from D+1 on and the wind and solar forecasts from D on are not, so changing them
    leaves D's gate features as they were. The TSO's wind and solar forecast for D, due only by
    18:00 on D-1, moves the other features, which is why the rung that reads them is marked
    as not known at the gate."""
    base = hourly_inputs()
    day = berlin_midnight("2025-03-20")
    nxt = day + pd.Timedelta(days=1)
    changed = base.copy()
    changed.loc[changed.index >= day, ["price", "wind_fc_gw", "solar_fc_gw"]] += 100.0
    changed.loc[changed.index >= nxt, "load_fc_gw"] += 100.0
    on_day = (base.index >= day) & (base.index < nxt)
    gate = list(pf.GATE_FEATURES)
    pd.testing.assert_frame_equal(pf.features(base).loc[on_day, gate],
                                  pf.features(changed).loc[on_day, gate])
    tso = list(pf.TSO_WIND_PV_FEATURES)
    assert (pf.features(base).loc[on_day, tso] != pf.features(changed).loc[on_day, tso]).all().all()
    assert pf.RUNGS == {"last week": True, "linear regression": True, "LightGBM": True,
                        "LightGBM with TSO wind and PV": False, "realised price": False}


def test_the_holidays_are_the_nine_national_ones():
    """Easter Sunday 2025 fell on 20 April."""
    days = pf.german_holidays([2025])
    assert len(days) == 9
    assert {pd.Timestamp(d).strftime("%m-%d") for d in days} == {
        "01-01", "04-18", "04-21", "05-01", "05-29", "06-09", "10-03", "12-25", "12-26"}


def test_the_models_train_only_on_days_before_the_window():
    """Every model trains on delivery hours before the window, and a forecast for a day of the
    window reads no price of that day or later: changing the prices from a day on leaves the
    forecasts of the days before it as they were, for every rung but the realised price."""
    pytest.importorskip("lightgbm")
    base = hourly_inputs()
    start, end = berlin_midnight("2025-04-01"), berlin_midnight("2025-04-08")
    forecasts, meta = pf.fit_and_forecast(base, start, end)
    assert meta["training_end"] < start and meta["training_rows"] > 0
    assert list(forecasts) == list(pf.RUNGS)
    later = berlin_midnight("2025-04-03")
    changed = base.copy()
    changed.loc[changed.index >= later, "price"] += 500.0
    again, _ = pf.fit_and_forecast(changed, start, end)
    for name in pf.RUNGS:
        before = forecasts[name].index < later
        if name == "realised price":
            assert (again[name][~before] != forecasts[name][~before]).all()
        else:
            pd.testing.assert_series_equal(again[name][before], forecasts[name][before])


def test_a_missing_input_in_the_window_is_refused():
    """A missing input would otherwise reach a model as a guess; the forecast stops instead."""
    pytest.importorskip("lightgbm")
    base = hourly_inputs()
    start, end = berlin_midnight("2025-04-01"), berlin_midnight("2025-04-08")
    base.loc[base.index == start + pd.Timedelta(hours=5), "load_fc_gw"] = np.nan
    with pytest.raises(ValueError, match="missing for 1 delivery hours"):
        pf.fit_and_forecast(base, start, end)


def test_each_step_waits_for_noon_on_the_day_before():
    """Quarter-hours from 29 March 2025, Berlin time: the forecast for the window's first day
    exists before the window, that for 30 March from 12:00 on 29 March (step 48), and that for
    31 March from 12:00 on 30 March, the day of the switch to summer time, 11 hours after its
    midnight at step 96, so step 140. The index counts seconds, as load_year's does: compared
    as integers with nanosecond issue times, every issue once fell after the window, and B3
    planned every step on the forecast for 24 hours earlier."""
    index = pd.date_range(berlin_midnight("2025-03-29"), berlin_midnight("2025-04-01"),
                          freq="15min", inclusive="left")
    for unit in ("s", "ns"):
        issued = pf.issued_steps(index.as_unit(unit))
        local = index.tz_convert("Europe/Berlin")
        assert (issued[local.day == 29] == 0).all(), unit
        assert (issued[local.day == 30] == 48).all(), unit
        assert (issued[local.day == 31] == 140).all(), unit
    assert local[140].strftime("%d %H:%M") == "30 12:00"


def test_hourly_forecasts_hold_across_their_quarter_hours():
    index = pd.date_range("2025-01-01 00:00", periods=8, freq="15min", tz="UTC")
    hourly = pd.Series([10.0, 20.0], index=index[::4])
    assert pf.to_steps(hourly, index).tolist() == [10.0] * 4 + [20.0] * 4


def test_accuracy_counts_negative_hours_caught():
    price = pd.Series([-5.0, -1.0, 10.0, 20.0])
    forecast = pd.Series([-2.0, 3.0, -1.0, 20.0])
    scores = pf.accuracy(forecast, price)
    assert scores["forecast_mae_eur_mwh"] == pytest.approx((3 + 4 + 11 + 0) / 4)
    assert scores["forecast_bias_eur_mwh"] == pytest.approx((3 + 4 - 11 + 0) / 4)
    assert (scores["negative_hours"], scores["forecast_negative_hours"],
            scores["negative_hours_caught"]) == (2, 2, 1)


def _two_days(spike: float):
    """Two days of hours: wind only in the first 14 hours, a price that rises too slowly for
    storing to pay but makes the earliest hours the cheapest to store in, and on the second
    day a price spike of `spike` EUR/MWh in its first four hours, in the forecast only."""
    n = 48
    wind = np.where(np.arange(n) < 14, 30.0, 0.0)
    pv = np.zeros(n)
    price = 50.0 + 0.1 * np.arange(n)
    forecast = price.copy()
    forecast[24:28] += spike
    return wind, pv, price, forecast


def test_b3_ignores_a_forecast_before_it_is_issued():
    """The forecast for the second day exists from 12:00 on the first, step 12. Before that,
    B3 plans those hours on the forecast for 24 hours earlier, so a spike in the second day's
    forecast cannot change what it does in the first twelve hours. Without issue times it
    does: that is the look-ahead the issue times remove."""
    run = RunConfig(dt=1.0, horizon_steps=24, plant=PlantConfig())
    issued = np.r_[np.zeros(24, dtype=int), np.full(24, 12)]

    def b3(spike: float, issued_at):
        wind, pv, price, forecast = _two_days(spike)
        return b3_rolling(wind, pv, price, wind, pv, forecast, run, issued=issued_at)["p_bat"]

    calm, spiked = b3(0.0, issued), b3(400.0, issued)
    np.testing.assert_array_equal(calm[:12], spiked[:12])
    assert not np.allclose(calm[12:], spiked[12:])
    assert not np.allclose(b3(0.0, None)[:12], b3(400.0, None)[:12])


def test_a_true_forecast_issued_in_time_plans_as_the_exact_synthetic_one():
    """B3 on a price forecast that is the true price, issued before the window, with exact
    generation forecasts, plans as B3 on the synthetic forecast with no error: the forecast
    path changes where the prices and the mask come from, nothing else."""
    n = 96
    hour = np.arange(n) * 0.25 % 24
    rng = np.random.default_rng(3)
    wind = np.clip(25 + 10 * np.sin(np.arange(n) / 20) + 2 * rng.standard_normal(n), 0, 50)
    pv = 30 * np.clip(np.sin(np.pi * (hour - 6) / 12), 0, None)
    price = 70 + 40 * np.sin(2 * np.pi * (hour - 18) / 24) - 2.0 * pv
    run = RunConfig(dt=0.25, horizon_steps=32, plant=PlantConfig(conn_mw=40.0),
                    forecast_sigma=0.0)
    synthetic = run_ladder(wind, pv, price, run, premium_rate=8.0)
    forecast = run_ladder(wind, pv, price, run, premium_rate=8.0,
                          price_forecast=(price, np.zeros(n, dtype=int)))
    b3 = "B3 rolling MPC"
    np.testing.assert_allclose(forecast[b3]["p_bat"], synthetic[b3]["p_bat"])
    assert forecast[b3]["cost"]["net_revenue"] == pytest.approx(
        synthetic[b3]["cost"]["net_revenue"])
    assert forecast[b3]["price_error_scale_eur_mwh"] is None
