"""No forecast known at the gate may use anything published after 12:00 on D-1."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from bessbid import features, forecast
from f2b.weather import PUBLICATION_LATENCY_H, SITES, VARIABLES, VINTAGES

RNG = np.random.default_rng(0)


@pytest.fixture(scope="module")
def inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    idx = pd.date_range("2024-11-01", "2025-02-02", freq="h", tz="UTC", inclusive="left")
    hourly = pd.DataFrame({"price": RNG.normal(80, 40, len(idx)),
                           "load_fc_gw": RNG.normal(55, 8, len(idx)),
                           "wind_fc_gw": RNG.uniform(2, 45, len(idx)),
                           "solar_fc_gw": RNG.uniform(0, 30, len(idx))}, index=idx)
    cols = [f"{s}|{v}|d{n}" for s in SITES for v in VARIABLES for n in VINTAGES]
    weather = pd.DataFrame(RNG.uniform(0, 15, (len(idx), len(cols))), index=idx, columns=cols)
    return hourly, weather


def test_issue_time_is_noon_berlin_on_the_day_before_across_clock_changes() -> None:
    idx = pd.date_range("2025-03-28", "2025-04-01", freq="h", tz="UTC")
    issued = features.issue_time(idx).tz_convert("Europe/Berlin")
    assert set(issued.hour) == {12}
    assert ((features.delivery_day(idx) - issued.tz_localize(None).normalize())
            == pd.Timedelta(days=1)).all()


def test_every_weather_run_is_published_before_the_gate() -> None:
    idx = pd.date_range("2025-01-01", "2026-01-01", freq="h", tz="UTC", inclusive="left")
    end = idx + pd.Timedelta(hours=1)
    n = features.weather_vintage(idx)
    published = end - pd.to_timedelta(n * 24, unit="h") + pd.Timedelta(hours=PUBLICATION_LATENCY_H)
    assert (published <= features.issue_time(idx)).all()
    assert set(np.unique(n)) == set(VINTAGES)


@pytest.mark.parametrize("name", [n for n, r in forecast.RUNGS.items()
                                  if r.known_at_gate and r.features])
def test_features_ignore_everything_after_the_gate(inputs, name: str) -> None:
    """Corrupt all that is unknown at the gate for one delivery day; its features must not move."""
    hourly, weather = inputs
    cols = forecast.FEATURE_SETS[forecast.RUNGS[name].features]
    day = pd.Timestamp("2025-01-15")
    clean = features.build(hourly, weather)
    target = features.delivery_day(clean.index) == day

    h, w = hourly.copy(), weather.copy()
    start = day.tz_localize("Europe/Berlin").tz_convert("UTC")
    h.loc[h.index >= start, ["price", "wind_fc_gw", "solar_fc_gw"]] = 1e6
    h.loc[h.index >= start + pd.Timedelta(days=1), "load_fc_gw"] = 1e6
    issue = start - pd.Timedelta(hours=12)
    for n in VINTAGES:
        late = w.index - pd.Timedelta(days=n) + pd.Timedelta(hours=PUBLICATION_LATENCY_H) > issue
        w.loc[late, [c for c in w.columns if c.endswith(f"|d{n}")]] = 1e6
    dirty = features.build(h, w)
    pd.testing.assert_frame_equal(clean.loc[target, cols], dirty.loc[target, cols])


def test_the_reference_rung_does_read_past_the_gate(inputs) -> None:
    """The check above can fail: the rung marked as unknown at the gate moves."""
    hourly, weather = inputs
    cols = forecast.FEATURE_SETS["market and TSO wind and PV"]
    h = hourly.copy()
    h.loc[h.index >= pd.Timestamp("2025-01-15", tz="Europe/Berlin"), "wind_fc_gw"] = 1e6
    clean, dirty = features.build(hourly, weather), features.build(h, weather)
    target = features.delivery_day(clean.index) == pd.Timestamp("2025-01-15")
    assert not clean.loc[target, cols].equals(dirty.loc[target, cols])


def test_radiation_is_read_from_the_label_at_the_end_of_the_hour(inputs) -> None:
    _, weather = inputs
    hour = pd.DatetimeIndex(["2025-01-15 11:00"], tz="UTC")
    n = features.weather_vintage(hour)[0]
    onshore = [s for s in SITES if not s.startswith("OFF_")]
    want = weather.loc["2025-01-15 12:00+00:00",
                       [f"{s}|shortwave_radiation|d{n}" for s in onshore]].mean()
    assert features.weather_features(weather, hour)["radiation_wm2"].iloc[0] == pytest.approx(want)


def test_training_ends_before_the_month_it_forecasts(inputs) -> None:
    f = features.build(*inputs)
    train, target = next(forecast.monthly_splits(f, "2025-01", "2025-01"))
    first = pd.Timestamp("2025-01-01", tz="Europe/Berlin")
    assert train.index.max() < first <= target.index.min()
    assert len(target) == 31 * 24
