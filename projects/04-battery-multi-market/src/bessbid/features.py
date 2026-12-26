"""Inputs of the price forecast for delivery day D, issued at 12:00 Berlin time on D-1.

Prices, the TSO forecasts and the calendar come from Project 02 (`hybrid.price_forecast`, whose
docstring lists when each is published). This module adds what Project 02 lacks: weather
forecasts for D itself, as issued before the gate, through Project 03's loader (`f2b.weather`).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from f2b.weather import OFFSHORE, SITES, VINTAGES, vintage_for_lead
from hybrid.price_forecast import BERLIN, GATE_FEATURES, TSO_WIND_PV_FEATURES
from hybrid.price_forecast import features as market_features

WEATHER_FEATURES = ("wind_onshore_ms", "wind_onshore_power", "wind_offshore_power",
                    "radiation_wm2", "temperature_c")
RATED_WIND_MS = 12.0         # wind speed at which the power proxy reaches 1


def delivery_day(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The Berlin calendar day of each delivery hour, as naive midnights."""
    return index.tz_convert(BERLIN).tz_localize(None).normalize()


def issue_time(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """12:00 Berlin time on the day before each delivery hour's day, in UTC."""
    noon = delivery_day(index) - pd.Timedelta(hours=12)
    return noon.tz_localize(BERLIN).tz_convert("UTC")


def weather_vintage(index: pd.DatetimeIndex) -> np.ndarray:
    """Which previous-day run each delivery hour may use.

    The lead runs from the issue time to the END of the hour, because the hour's radiation is
    labelled there; Project 03's publication latency comes on top.
    """
    lead = (index.tz_convert("UTC") + pd.Timedelta(hours=1) - issue_time(index))
    return vintage_for_lead(np.asarray(lead / pd.Timedelta(hours=1), float))


def weather_features(weather: pd.DataFrame, index: pd.DatetimeIndex) -> pd.DataFrame:
    """National weather features per delivery hour, from the newest run known at the gate.

    weather: `f2b.weather.fetch_previous_runs`'s frame, columns `<site>|<variable>|d<N>`.
    index: hourly delivery hours, UTC, each labelled by its start.
    Returns WEATHER_FEATURES on `index`; NaN where the run is missing.
    """
    vintage = weather_vintage(index)
    if not set(np.unique(vintage)) <= set(VINTAGES):
        raise ValueError(f"no cached run is old enough for vintages {np.unique(vintage)}")
    onshore = [s for s in SITES if s not in OFFSHORE]
    out = pd.DataFrame(np.nan, index=index, columns=list(WEATHER_FEATURES))
    for n in VINTAGES:
        def over_hour(sites, variable, power=False):
            """Mean over sites of a variable, averaged over the hour's two end points."""
            x = weather[[f"{s}|{variable}|d{n}" for s in sites]]
            if power:
                x = (x / RATED_WIND_MS).clip(0.0, 1.0) ** 3
            x = x.mean(axis=1, skipna=False)
            return 0.5 * (x + x.shift(-1, freq="h").reindex(x.index))

        radiation = weather[[f"{s}|shortwave_radiation|d{n}" for s in onshore]]
        block = pd.DataFrame({
            "wind_onshore_ms": over_hour(onshore, "wind_speed_100m"),
            "wind_onshore_power": over_hour(onshore, "wind_speed_100m", power=True),
            "wind_offshore_power": over_hour(list(OFFSHORE), "wind_speed_100m", power=True),
            # a mean over the hour BEFORE its label, so the hour from t is labelled t + 1 h
            "radiation_wm2": radiation.mean(axis=1, skipna=False).shift(-1, freq="h")
                                      .reindex(weather.index),
            "temperature_c": over_hour(onshore, "temperature_2m")}).reindex(index)
        out[vintage == n] = block[vintage == n]
    return out


def build(hourly: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    """Every feature of every rung per delivery hour, plus the realised `price`.

    hourly: `hybrid.price_forecast.load_inputs`'s frame.
    """
    f = market_features(hourly).join(weather_features(weather, hourly.index))
    f["price"] = hourly["price"]
    return f


FEATURE_SETS = {
    "market": list(GATE_FEATURES),
    "market and weather": list(GATE_FEATURES) + list(WEATHER_FEATURES),
    "market and TSO wind and PV": list(GATE_FEATURES) + list(TSO_WIND_PV_FEATURES),
}
