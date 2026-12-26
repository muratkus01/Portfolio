"""Day-ahead price forecast for B3: one forecast per delivery day D, issued at 12:00 Berlin
time on D-1, the day-ahead gate closure, from what is published by then.

What each input is, and when it is published (Energy-Charts serves the forecasts without a
publication time, so the times below are the deadlines of the EU transparency regulation,
543/2013, not observed times):

    input                                         published                        at 12:00 D-1
    day-ahead prices up to the end of D-1         after the auction at 12:00 D-2   known
    TSO day-ahead total load forecast for D       by 10:00 on D-1 (Art. 6.1(b))    known
    TSO day-ahead wind and solar forecast for D-1 by 18:00 on D-2 (Art. 14.1(d))   known
    TSO day-ahead wind and solar forecast for D   by 18:00 on D-1 (Art. 14.1(d))   NOT known
    calendar: hour, weekday, holiday, season      always                           known

The forecast ladder (RUNGS), as in Project 03: the price of the same hour a week earlier; a
linear regression and LightGBM on the inputs known at the gate; and two references that a
controller at the gate could not have: LightGBM that also reads the TSO's wind and solar
forecast for D, due only six hours after the gate, which shows what a wind and PV forecast at
the gate would add; and the realised price, under which B3 errs on generation only.

Each model is fitted once per window, on every delivery day before the window's first day:
those days' prices are all published by 12:00 on the day before the window, so a forecast for
any day of the window uses no price it could not know.
"""
from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pandas as pd

from . import data  # noqa: F401  (puts datakit on sys.path)

BERLIN = "Europe/Berlin"
# hours before the delivery day's local midnight at which its forecast is issued: 12:00 D-1
ISSUE_HOURS_BEFORE = 12

# Inputs known at the gate, by feature: calendar of the delivery hour, prices of D-1 and D-7,
# the TSO's load forecast for D and its wind and solar forecast for D-1.
GATE_FEATURES = ("hour", "weekday", "holiday", "doy_sin", "doy_cos",
                 "price_d1", "price_d7", "price_d1_mean", "price_d1_min", "price_d1_max",
                 "load_fc_gw", "wind_d1_mean_gw", "solar_d1_gw")
# The TSO's wind and solar forecast for D itself, due by 18:00 on D-1, after the gate.
TSO_WIND_PV_FEATURES = ("wind_fc_gw", "solar_fc_gw", "residual_fc_gw")

# The ladder in its order: name -> whether every input is known at 12:00 on D-1.
RUNGS = {
    "last week": True,
    "linear regression": True,
    "LightGBM": True,
    "LightGBM with TSO wind and PV": False,
    "realised price": False,
}

# Fixed, single-threaded and deterministic, so that a rerun reproduces every cell; set before
# either window was forecast and not tuned on them. LightGBM's own API, which needs no
# scikit-learn.
LGBM_PARAMS = {"objective": "regression", "learning_rate": 0.05, "num_leaves": 31,
               "min_data_in_leaf": 20, "bagging_fraction": 1.0, "feature_fraction": 1.0,
               "seed": 0, "num_threads": 1, "deterministic": True, "force_row_wise": True,
               "verbose": -1}
LGBM_ROUNDS = 400

# Energy-Charts' production types of the TSO's day-ahead forecasts that load_inputs reads.
_FORECAST_TYPES = ("load", "wind_onshore", "wind_offshore", "solar")


def load_inputs(years: list[int]) -> pd.DataFrame:
    """Hourly prices and TSO day-ahead forecasts from Energy-Charts, through datakit's cache.

    years: the calendar years to cover, e.g. [2024, 2025]; prices also cover the year before
        the first, for the lags of its first week.
    Returns a frame on an hourly UTC index with `price` (EUR/MWh, the mean of the hour's
    products), `load_fc_gw`, `wind_fc_gw` (onshore plus offshore) and `solar_fc_gw` (GW, the
    TSO's day-ahead forecasts, hourly means of quarter-hours).
    """
    import datakit

    prices = [datakit.day_ahead_price(f"{y}-01-01", f"{y + 1}-01-01")["price_eur_per_mwh"]
              for y in [years[0] - 1, *years]]
    price = pd.concat(prices)
    price = price[~price.index.duplicated(keep="first")].resample("1h").mean()
    kinds = {}
    for kind in _FORECAST_TYPES:
        # Energy-Charts includes the end date, so a year's file also holds the next year's
        # first day: each stamp is kept once
        series = pd.concat([datakit.public_power_forecast(f"{y}-01-01", f"{y + 1}-01-01",
                                                          kind, "day-ahead").iloc[:, 0]
                            for y in years])
        kinds[kind] = series[~series.index.duplicated(keep="first")]
    out = pd.DataFrame({"price": price})
    columns = {"load": kinds["load"], "wind": kinds["wind_onshore"].add(kinds["wind_offshore"]),
               "solar": kinds["solar"]}
    for column, series in columns.items():
        out[f"{column}_fc_gw"] = series.resample("1h").mean().reindex(out.index) / 1000.0
    return out


def german_holidays(years) -> set[date]:
    """The nine public holidays observed in every German state, for each of `years`."""
    from dateutil.easter import easter

    out = set()
    for y in years:
        e = easter(y)
        out |= {date(y, 1, 1), e - timedelta(days=2), e + timedelta(days=1), date(y, 5, 1),
                e + timedelta(days=39), e + timedelta(days=50), date(y, 10, 3),
                date(y, 12, 25), date(y, 12, 26)}
    return out


def features(hourly: pd.DataFrame) -> pd.DataFrame:
    """Every feature of GATE_FEATURES and TSO_WIND_PV_FEATURES for each delivery hour.

    hourly: `load_inputs`'s frame. A delivery hour of day D reads the prices of D-1 and D-7,
    the TSO's load forecast for D, its wind and solar forecast for D-1 and the calendar; only
    TSO_WIND_PV_FEATURES read the wind and solar forecast for D.
    Returns a frame on hourly's index; NaN where an input is missing.
    """
    idx = hourly.index
    local = idx.tz_convert(BERLIN)
    day = local.tz_localize(None).normalize()            # the Berlin delivery day
    prev = day - pd.Timedelta(days=1)
    f = pd.DataFrame(index=idx)
    f["hour"] = local.hour
    f["weekday"] = local.dayofweek
    f["holiday"] = pd.Index(day.date).isin(german_holidays(sorted(set(local.year)))).astype(int)
    angle = 2 * np.pi * local.dayofyear.to_numpy() / 365.25
    f["doy_sin"], f["doy_cos"] = np.sin(angle), np.cos(angle)
    price = hourly["price"]
    f["price_d1"] = price.shift(24, freq="h").reindex(idx)
    f["price_d7"] = price.shift(168, freq="h").reindex(idx)
    daily = price.groupby(day).agg(["mean", "min", "max"])
    for stat in ("mean", "min", "max"):
        f[f"price_d1_{stat}"] = daily[stat].reindex(prev).to_numpy()
    f["load_fc_gw"] = hourly["load_fc_gw"]
    f["wind_d1_mean_gw"] = hourly["wind_fc_gw"].groupby(day).mean().reindex(prev).to_numpy()
    f["solar_d1_gw"] = hourly["solar_fc_gw"].shift(24, freq="h").reindex(idx)
    f["wind_fc_gw"] = hourly["wind_fc_gw"]
    f["solar_fc_gw"] = hourly["solar_fc_gw"]
    f["residual_fc_gw"] = hourly["load_fc_gw"] - hourly["wind_fc_gw"] - hourly["solar_fc_gw"]
    return f


def _design(f: pd.DataFrame) -> np.ndarray:
    """The linear regression's design matrix: one column per hour of the day (24, so no
    intercept), per weekday but Monday, then holiday, season and the numeric gate features."""
    hours = (f["hour"].to_numpy()[:, None] == np.arange(24)).astype(float)
    days = (f["weekday"].to_numpy()[:, None] == np.arange(1, 7)).astype(float)
    numeric = f[[c for c in GATE_FEATURES if c not in ("hour", "weekday")]].to_numpy(float)
    return np.hstack([hours, days, numeric])


def fit_and_forecast(hourly: pd.DataFrame, window_start: pd.Timestamp,
                     window_end: pd.Timestamp) -> tuple[dict[str, pd.Series], dict]:
    """Every rung's forecast for the delivery hours of a window.

    hourly: `load_inputs`'s frame. window_start, window_end: the window, tz-aware, starting at
    a Berlin midnight; window_end is the first instant after it.
    Returns ({rung: forecast price per delivery hour, EUR/MWh, on the window's hours},
    {"training_start", "training_end": first and last training hour, "training_rows"}).
    The models train on every delivery hour before window_start whose features are complete.
    Raises ValueError where a forecast feature is missing inside the window.
    """
    import lightgbm

    f = features(hourly)
    y = hourly["price"]
    inside = (f.index >= window_start) & (f.index < window_end)
    gate, full = list(GATE_FEATURES), list(GATE_FEATURES) + list(TSO_WIND_PV_FEATURES)
    train = (f.index < window_start) & f[full].notna().all(axis=1).to_numpy() & y.notna().to_numpy()
    missing = f.loc[inside, full].isna().any(axis=1)
    if missing.any():
        raise ValueError(f"forecast inputs missing for {int(missing.sum())} delivery hours of the "
                         f"window, the first at {missing[missing].index[0]}")
    fx, fy, wx = f[train], y[train].to_numpy(), f[inside]
    out = {"last week": wx["price_d7"].astype(float),
           "linear regression": pd.Series(
               _design(wx) @ np.linalg.lstsq(_design(fx), fy, rcond=None)[0], index=wx.index)}
    for name, cols in (("LightGBM", gate), ("LightGBM with TSO wind and PV", full)):
        model = lightgbm.train(LGBM_PARAMS, lightgbm.Dataset(fx[cols].to_numpy(float), fy),
                               num_boost_round=LGBM_ROUNDS)
        out[name] = pd.Series(model.predict(wx[cols].to_numpy(float)), index=wx.index)
    out["realised price"] = y[inside].astype(float)
    meta = {"training_start": fx.index[0], "training_end": fx.index[-1],
            "training_rows": int(train.sum())}
    return {name: out[name] for name in RUNGS}, meta


def to_steps(forecast: pd.Series, index: pd.DatetimeIndex) -> np.ndarray:
    """An hourly forecast held across the steps of each hour, as load_year holds hourly
    prices. forecast: per delivery hour. index: the window's step timestamps, UTC."""
    return forecast.reindex(index, method="ffill").to_numpy(float)


def issued_steps(index: pd.DatetimeIndex) -> np.ndarray:
    """For each step, the first step at which its forecast exists: 12:00 Berlin time on the day
    before the step's day, or 0 where that lies before the window.

    index: the window's step timestamps, tz-aware, e.g. a load_year frame's index.
    """
    local = index.tz_convert(BERLIN)
    midnight = local.tz_localize(None).normalize()
    issue = (midnight - pd.Timedelta(hours=ISSUE_HOURS_BEFORE)).tz_localize(BERLIN)
    # compared as timestamps, not as integers: load_year's index counts seconds, not the
    # nanoseconds of a computed one, and its integers would put every issue after the window
    return np.asarray(index.searchsorted(issue.tz_convert(index.tz), side="left"))


def accuracy(forecast: pd.Series, price: pd.Series) -> dict:
    """How close a forecast came to the realised prices, per delivery hour.

    Returns mean absolute and root-mean-square error and bias (forecast minus price, EUR/MWh),
    and the hours with a negative price: realised, forecast, and both."""
    err = forecast.to_numpy(float) - price.to_numpy(float)
    neg, fneg = price.to_numpy() < 0, forecast.to_numpy() < 0
    return {"forecast_mae_eur_mwh": float(np.mean(np.abs(err))),
            "forecast_rmse_eur_mwh": float(np.sqrt(np.mean(err ** 2))),
            "forecast_bias_eur_mwh": float(np.mean(err)),
            "negative_hours": int(neg.sum()), "forecast_negative_hours": int(fneg.sum()),
            "negative_hours_caught": int((neg & fneg).sum())}
