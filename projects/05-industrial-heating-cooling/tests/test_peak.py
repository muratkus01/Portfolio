"""Load control, the plan under a limit, and the comparison of demand charges."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from heatcool import controllers, peak, planner, year
from heatcool.plant import Orders, Site, State, operate

SITE = Site()
FULL = (70.0, 60.0)


def test_cooling_within_is_the_inverse_of_the_chillers_power() -> None:
    for cooling in (10.0, 44.0, 100.0, 220.0):
        power = SITE.chiller_power(0.0, cooling, FULL)
        assert SITE.cooling_within(power, FULL[1]) == pytest.approx(cooling)
    assert SITE.cooling_within(1000.0, FULL[1]) == SITE.chiller_kw


def test_a_limit_that_never_binds_changes_nothing() -> None:
    orders, state = Orders(100.0, 50.0, 150.0), State(200.0, 20.0)
    free = operate(SITE, state, orders, 140.0, 80.0, FULL)
    assert operate(replace(SITE, limit_kw=500.0), state, orders, 140.0, 80.0, FULL) == free


def test_load_control_sheds_boiler_then_heat_pump_and_gas_steps_in() -> None:
    orders, state = Orders(100.0, 50.0, 150.0), State(20.0, 20.0)
    _, free = operate(SITE, state, orders, 140.0, 120.0, FULL)
    assert free["electric"] == pytest.approx(50) and free["heat_pump"] == pytest.approx(100)
    without_boiler = free["electricity"] - 50 / SITE.electric_boiler
    _, some = operate(replace(SITE, limit_kw=without_boiler + 10), state, orders, 140.0, 120.0,
                      FULL)
    assert some["heat_pump"] == pytest.approx(100)
    assert some["electric"] == pytest.approx(10 * SITE.electric_boiler)
    limit = without_boiler - 8
    _, less = operate(replace(SITE, limit_kw=limit), state, orders, 140.0, 120.0, FULL)
    assert less["electric"] < 1e-9 and 20 <= less["heat_pump"] < 100
    assert less["electricity"] == pytest.approx(limit)
    assert less["gas_heat"] > free["gas_heat"] and less["short"] == 0


def test_the_cold_tank_helps_but_cooling_comes_first() -> None:
    site = replace(SITE, limit_kw=40.0)
    after, row = operate(site, State(300.0, 42.0), Orders(), 160.0, 10.0, FULL)
    assert after.cold < 42 and row["electricity"] == pytest.approx(40)
    after, row = operate(site, State(300.0, 0.0), Orders(), 160.0, 10.0, FULL)
    assert row["electricity"] > 40 and row["warm"] == 0 and row["chiller"] == pytest.approx(160)


def test_the_plan_cools_ahead_of_a_peak() -> None:
    """A load peak it knows: with a limit the cold tank is full before and used in it."""
    cooling = np.array([60.0, 60, 60, 60, 190, 60, 60, 60])
    args = (np.full(8, 100.0), cooling, np.full(8, 15.0), np.full(8, 25.0), 0.0)
    state = State(300.0, 0.0)

    def highest(site: Site) -> float:
        p = planner.plan(site, state, *args, gap=1e-6)
        now, out = state, []
        full = np.array(site.chiller_full_kw(args[3]))
        for t in range(8):
            now, row = operate(site, now, planner.orders(p, t), cooling[t], 15.0,
                               tuple(full[:, t]))
            out.append(row["electricity"])
        return max(out)
    site = replace(SITE, electric_boiler_kw=0.0)
    free = highest(site)
    full = float(site.chiller_full_kw(25.0)[1])
    least = site.chiller_power(0.0, 190.0 - site.cold_kwh * (1 - site.cold_loss), (full, full))
    assert highest(replace(site, limit_kw=least + 0.5)) == pytest.approx(least + 0.5, abs=0.3)
    assert free > least + 5


def _limits(costs: dict[float, tuple[float, float]]) -> pd.DataFrame:
    return pd.DataFrame([{"controller": "a", "limit_kw": k, "cost_eur": c, "peak_kw": p}
                         for k, (c, p) in costs.items()])


def test_compare_never_uses_the_test_year_to_choose() -> None:
    before = _limits({50.0: (1100, 50), 60.0: (1050, 60), np.inf: (1000, 80)})
    now = _limits({50.0: (1100, 90), 60.0: (1050, 60), np.inf: (1000, 80)})
    t = peak.compare(before, now).set_index(["charge_eur_per_kw", "limit"])
    assert t.loc[(100.0, "chosen on 2024"), "limit_kw"] == 50          # it fails in the test year
    assert t.loc[(100.0, "chosen on 2024"), "cost_eur"] == 1100 + 9000
    assert t.loc[(100.0, "best in hindsight"), "limit_kw"] == 60
    assert t.loc[(0.0, "chosen on 2024"), "limit_kw"] == np.inf
    assert (t["cost_eur"] == t["energy_eur"] + t["peak_eur"]).all()


def test_quarter_hours() -> None:
    index = pd.date_range("2023-06-19", periods=120, freq="min")
    week = pd.DataFrame({"a": 10.0, "b": 0.0}, index)
    week.iloc[60:75, 1] = 40.0
    out = peak.quarter_hours(week, ["a", "b"])
    assert out == {"highest_hour_kw": 20.0, "highest_quarter_hour_kw": 50.0, "ratio": 2.5}


def test_every_controller_serves_all_loads_under_a_limit() -> None:
    index = pd.date_range(pd.Timestamp("2025-06-02", tz=year.ZONE).tz_convert("UTC"),
                          periods=48, freq="h")
    hour = index.tz_convert(year.ZONE).hour
    x = pd.DataFrame({"spot": 80.0, "co2_g": 400.0, "outdoor": 28.0,
                      "cooling": np.where((hour > 7) & (hour < 18), 150.0, 40.0),
                      "hot": np.where((hour > 5) & (hour < 16), 90.0, 12.0)}, index)
    x = x.assign(cooling_forecast=x["cooling"] * 0.9, hot_forecast=x["hot"] * 1.1)
    site = replace(SITE, limit_kw=62.0, electric_boiler_kw=0.0)
    for name, settings in (("setpoint", {"low": 0.35, "high": 0.7}),
                           ("rolling", {"horizon": 24, "exact": 4})):
        log = controllers.run(site, x, name, settings)
        assert log["warm"].sum() < 1e-6 and log["short"].sum() < 1e-6
        assert log["electricity"].max() <= 62.0 + 1e-6


def test_the_chiller_holds_the_floor_of_the_cold_tank() -> None:
    state = State(300.0, 30.0)
    after, _ = operate(SITE, state, Orders(chiller=100.0), 125.0, 10.0, FULL)
    assert after.cold < 6                                 # more load than the plan expected
    after, row = operate(SITE, state, Orders(chiller=100.0, cold_floor=20.0), 125.0, 10.0, FULL)
    assert after.cold == pytest.approx(20) and row["chiller"] > 100
    _, row = operate(SITE, state, Orders(chiller=100.0, cold_floor=20.0), 90.0, 10.0, FULL)
    assert row["chiller"] == pytest.approx(100)           # enough anyway: as planned


def test_random_hours_keep_the_limit_whenever_cooling_allows_it() -> None:
    rng = np.random.default_rng(5)
    for _ in range(2000):
        site = replace(SITE, limit_kw=rng.uniform(5, 90))
        state = State(rng.uniform(0, site.hot_kwh), rng.uniform(0, site.cold_kwh))
        cooling = rng.uniform(0, 200)
        orders = Orders(rng.uniform(20, 100), rng.uniform(0, 100), rng.uniform(0, 220))
        _, row = operate(site, state, orders, cooling, rng.uniform(0, 150), FULL)
        least = max(cooling - state.cold * (1 - site.cold_loss), 0.0)
        needed = site.chiller_power(0.0, least, FULL)
        assert row["electricity"] <= max(site.limit_kw, needed) + 1e-6
        assert row["warm"] < 1e-9
