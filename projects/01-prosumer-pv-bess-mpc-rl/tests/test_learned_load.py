"""The learned load forecast: information set, fallback, and use by B3. Synthetic, always runs."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from prosumer.baselines.rolling import (InformationModel, b3_rolling_realistic,
                                        forecast_arrays)
from prosumer.data import learned_load as ll
from prosumer.model import site
from prosumer.scenarios import EXTENSION_RUN as RUN


def _load(days=28, seed=0):
    idx = pd.date_range("2025-03-03", periods=days * 96, freq="15min",
                        tz="Europe/Berlin").tz_convert("UTC")
    h = (np.arange(len(idx)) % 96) / 4
    rng = np.random.default_rng(seed)
    x = 0.2 + 0.6 * ((h > 18) & (h < 22)) + 0.1 * rng.random(len(idx))
    return pd.Series(x, index=idx, name="load_kw")


def test_every_feature_is_at_least_36_hours_old():
    """Corrupting the load from 36 h before a step onward leaves that step's features alone."""
    load = _load()
    s = len(load) - 1
    clean = ll.load_features(load).iloc[s]
    bad = load.copy()
    bad.iloc[s - ll.MIN_LAG_STEPS + 1:] = 99.0
    corrupted = ll.load_features(bad).iloc[s]
    pd.testing.assert_series_equal(clean, corrupted)
    # ...and the window does reach that far: corrupting one more step changes something.
    bad.iloc[s - ll.MIN_LAG_STEPS] = 99.0
    assert not ll.load_features(bad).iloc[s].equals(clean)


def test_the_lag_budget_covers_the_longest_mpc_window():
    """B3's window is at most 35.75 h, so a forecast 36 h old is known at every decision."""
    assert ll.MIN_LAG_STEPS >= RUN.horizon_steps


def test_linear_model_recovers_a_weekly_pattern():
    """A load that repeats every week is forecast exactly from last week's load."""
    days = 42
    week = np.tile(_load(days=7).to_numpy(), days // 7)
    idx = pd.date_range("2024-01-01", periods=len(week), freq="15min",
                        tz="Europe/Berlin").tz_convert("UTC")
    load = pd.Series(week, index=idx)
    f = ll.load_features(load)
    f["target"], f["household"] = load.to_numpy(), "X"
    model = ll.fit_load_model(f.dropna(), model="linear")
    fc = ll.predict_load(model, load).dropna()
    np.testing.assert_allclose(fc, load[fc.index], atol=1e-6)


def test_first_two_weeks_fall_back_to_the_standard_profile():
    load = _load()
    df = pd.DataFrame({"load_kw": load, "load_fc_kw": 0.5}, index=load.index)
    f = ll.load_features(load)
    f["target"], f["household"] = load.to_numpy(), "X"
    out = ll.with_learned_load(df, ll.fit_load_model(f.dropna(), model="linear"))
    first = ll.LAG_DAYS[-1] * 96
    assert (out["load_learned_kw"].iloc[:first] == 0.5).all()
    assert out["load_learned_kw"].iloc[first:].notna().all()


def test_b3_reads_the_learned_column_and_stays_feasible():
    load = _load(days=4)
    h = (np.arange(len(load)) % 96) / 4
    pv = np.clip(5 * np.sin(np.pi * (h - 6) / 14), 0, None)
    spot = 0.08 + 0.05 * np.cos(2 * np.pi * (h - 19) / 24)
    df = pd.DataFrame({"load_kw": load, "pv_kw": pv, "pv_fc_kw": pv,
                       "spot_eur_per_kwh": spot, "load_learned_kw": 0.3}, index=load.index)
    _, load_fc = forecast_arrays(df, InformationModel(load_forecast="learned"), 96)
    assert (load_fc == 0.3).all()
    pi, pe = 1.19 * spot + 0.19, np.maximum(0, 1.19 * spot - 0.01)
    r = b3_rolling_realistic(df, pi, pe, RUN, InformationModel(load_forecast="learned"),
                             terminal="none")
    assert sum(site.check_feasible(r, RUN.dt, RUN.site).values()) == 0
    with pytest.raises(ValueError, match="load_learned_kw"):
        forecast_arrays(df.drop(columns="load_learned_kw"),
                        InformationModel(load_forecast="learned"), 96)
