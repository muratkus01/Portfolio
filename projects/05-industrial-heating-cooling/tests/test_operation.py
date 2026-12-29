"""Site, planner and controllers on made-up loads: energy balances, limits, known answers."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd
import pytest
from heatcool import controllers, ladder, planner, year
from heatcool.components import PartLoad
from heatcool.plant import Orders, Site, State, bill, operate

SITE = Site()


def _year(days: int = 7, start: str = "2025-03-03", seed: int = 0) -> pd.DataFrame:
    """Loads and prices with a daily shape, from local midnight."""
    index = pd.date_range(pd.Timestamp(start, tz=year.ZONE).tz_convert("UTC"),
                          periods=24 * days, freq="h")
    rng = np.random.default_rng(seed)
    hour = index.tz_convert(year.ZONE).hour.to_numpy()
    work = (hour >= 6) & (hour < 18)
    x = pd.DataFrame({
        "spot": 80 + 60 * np.cos((hour - 19) / 24 * 2 * np.pi) + rng.normal(0, 10, len(index)),
        "co2_g": 400.0, "outdoor": 5 + 5 * np.sin(hour / 24 * 2 * np.pi),
        "cooling_forecast": np.where(work, 110.0, 15.0),
        "hot_forecast": np.where(work, 75.0, 12.0)}, index)
    x["cooling"] = x["cooling_forecast"] * rng.uniform(0.7, 1.3, len(x))
    x["hot"] = x["hot_forecast"] * rng.uniform(0.6, 1.4, len(x))
    return x


@pytest.mark.parametrize("name, settings", [
    ("gas_only", {}), ("setpoint", {"low": 0.5, "high": 0.9}),
    ("window", {"starts": (0, 11), "hours": 6, "floor": 0.3}),
    ("cheap_hours", {"hours": 10, "floor": 0.3}),
    ("rolling", {"horizon": 24, "exact": 4}), ("foresight", {"horizon": 48, "exact": 12})])
def test_every_controller_keeps_the_balances_and_limits(name: str, settings: dict) -> None:
    x = _year(3)
    log = controllers.run(SITE, x, name, settings)
    heat = log["heat_pump"] + log["electric"] + log["gas_heat"]
    before = np.r_[SITE.hot_kwh / 2, log["hot_level"].to_numpy()[:-1]]
    assert np.allclose(before * (1 - SITE.hot_loss) + heat - x["hot"] + log["short"],
                       log["hot_level"], atol=1e-6)
    before = np.r_[SITE.cold_kwh / 2, log["cold_level"].to_numpy()[:-1]]
    assert np.allclose(before * (1 - SITE.cold_loss) + log["chiller"] - x["cooling"]
                       + log["warm"], log["cold_level"], atol=1e-6)
    assert log["hot_level"].between(0, SITE.hot_kwh + 1e-6).all()
    assert log["cold_level"].between(0, SITE.cold_kwh + 1e-6).all()
    assert (log["chiller"] <= SITE.chiller_kw + 1e-6).all()
    on = log["heat_pump"] > 0
    assert log.loc[on, "heat_pump"].between(20 - 1e-6, 100 + 1e-6).all()
    # the heat pump's cold side never takes more than the chiller can give off at most
    source = log["heat_pump"] - [SITE.heat_pump_power(q) for q in log["heat_pump"]]
    kept = np.array(SITE.chiller_full_kw(x["outdoor"]))[0]
    most = log["chiller"] + [SITE.chiller_power(q, 0, (f, f))
                             for q, f in zip(log["chiller"], kept)]
    assert (source <= most + 1e-6).all()
    assert log["warm"].sum() < 1e-6 and log["short"].sum() < 1e-6


def test_plan_and_simulation_agree_when_the_loads_are_known() -> None:
    """The programme's own cost and the simulated bill: the same machines, written twice."""
    x = _year(2)
    state = State(SITE.hot_kwh / 2, SITE.cold_kwh / 2)
    p = planner.plan(SITE, state, x["spot"].to_numpy() + SITE.surcharge,
                     *(x[c].to_numpy() for c in ("cooling", "hot", "outdoor")), 0.0)
    full, rows = np.array(SITE.chiller_full_kw(x["outdoor"])), []
    for t in range(len(x)):
        state, row = operate(SITE, state, planner.orders(p, t), x["cooling"].iloc[t],
                             x["hot"].iloc[t], tuple(full[:, t]))
        rows.append(row)
    log = pd.DataFrame(rows, x.index)
    cost = bill(SITE, log, x)[["electricity_eur", "gas_eur", "starts_eur"]].to_numpy().sum()
    # the plan may book the chiller's fixed part on its cheaper mode, the site cannot
    assert cost == pytest.approx(p["cost"], rel=5e-3) and cost >= p["cost"] - 1e-6
    assert np.allclose(log["hot_level"], p["hot"], atol=0.01)


def test_better_information_never_costs_more() -> None:
    x = _year(5)
    cost = {name: controllers.run(SITE, x, name, k)["cost_eur"].sum() for name, k in (
        ("gas_only", {}), ("setpoint", {"low": 0.5, "high": 0.9}),
        ("foresight", {"horizon": 48, "exact": 24}))}
    assert cost["foresight"] < cost["setpoint"] < cost["gas_only"]


def test_flat_prices_leave_nothing_to_shift_for() -> None:
    """With one price and an ideal line the only choice left is to avoid losses and starts."""
    site = replace(SITE, chiller_line=PartLoad(0.0, 0.01), start_cost=0.0,
                   heat_pump_line=PartLoad(0.0, 0.01))
    x = _year(1).assign(spot=80.0, outdoor=30.0)       # both chiller modes at 40 deg C
    p = planner.plan(site, State(0.0, 0.0), x["spot"].to_numpy() + site.surcharge,
                     *(x[c].to_numpy() for c in ("cooling", "hot", "outdoor")), 0.0)
    assert p["cold"].max() < 1e-6                       # storing cold only loses it


def test_waste_heat_limits_the_heat_pump() -> None:
    state, full = State(300.0, 20.0), (60.0, 50.0)
    _, row = operate(SITE, state, Orders(heat_pump=100.0), 40.0, 10.0, full)
    waste = 40.0 + SITE.chiller_power(row["chiller"], 0, full)
    assert 0 < row["heat_pump"] < 100
    assert row["heat_pump"] - SITE.heat_pump_power(row["heat_pump"]) <= waste + 5
    _, row = operate(SITE, State(300.0, SITE.cold_kwh), Orders(heat_pump=100.0), 5.0, 10.0, full)
    assert row["heat_pump"] == 0                        # below the lowest load


def test_gas_boiler_covers_what_is_missing_and_a_full_tank_takes_no_more() -> None:
    full = (60.0, 50.0)
    after, row = operate(SITE, State(0.0, 20.0), Orders(), 30.0, 90.0, full)
    assert row["gas_heat"] == pytest.approx(90) and after.hot == 0 and row["short"] == 0
    assert row["gas"] == pytest.approx(100)             # 90 % efficient
    after, row = operate(SITE, State(SITE.hot_kwh, 20.0), Orders(electric=100.0),
                         30.0, 10.0, full)
    assert after.hot <= SITE.hot_kwh + 1e-9 and row["electric"] < 20


def test_chiller_power_below_and_above_the_lowest_load() -> None:
    full = (80.0, 60.0)
    assert SITE.chiller_power(220, 0, full) == pytest.approx(80)
    assert SITE.chiller_power(0, 110, full) == pytest.approx(60 * (0.09 + 0.91 * 0.5))
    # half the time at the lowest load costs half as much
    assert SITE.chiller_power(0, 22, full) == pytest.approx(SITE.chiller_power(0, 44, full) / 2)
    kept, rejected = SITE.chiller_full_kw(np.array([0.0, 20.0, 30.0]))
    assert kept[0] > rejected[0] and kept[2] == rejected[2]      # 40 deg C either way


def test_forecast_never_contains_the_day_it_is_for() -> None:
    index = pd.date_range("2023-03-06", periods=168, freq="h")
    day = np.repeat(np.arange(7.0), 24)
    out = year.expected(pd.DataFrame({"hot": day}, index))["hot"].to_numpy()[::24]
    assert out.tolist() == [2.5, 2.25, 2.0, 1.75, 1.5, 6.0, 5.0]


def test_repeated_weeks_follow_the_local_calendar() -> None:
    hours = pd.date_range("2023-03-06", periods=168, freq="h")
    weeks = {"winter": pd.DataFrame({"hot": np.arange(168.0)}, hours),
             "summer": pd.DataFrame({"hot": 1000 + np.arange(168.0)}, hours)}
    index = pd.date_range("2025-03-30 00:00", "2025-04-01 00:00", freq="h", tz="UTC")
    out = year.repeat(weeks, index)["hot"]
    # 30 March 2025 is a Sunday; the clock jumps from 2 to 3 at 1:00 UTC
    assert out["2025-03-30 00:00+00:00"] == 6 * 24 + 1
    assert out["2025-03-30 01:00+00:00"] == 6 * 24 + 3
    assert out["2025-03-31 22:00+00:00"] == 1000 + 24    # Tuesday 1 April, 0:00


def test_tomorrows_prices_are_unknown_until_one_o_clock() -> None:
    x = _year(3)
    x["spot"] = np.arange(72.0)
    ctx = controllers.Context.of(SITE, x)
    assert controllers.known_prices(ctx, 36, 72).tolist() == [
        *range(36, 48), *range(24, 48)]                  # day 2 at 12:00: today, then repeated
    assert controllers.known_prices(ctx, 37, 72).tolist() == list(range(37, 72))


def test_rolling_plan_does_not_look_at_what_it_cannot_know() -> None:
    """Changing the future loads and tomorrow's prices must not change the present order."""
    x = _year(3)
    other = x.copy()
    other.iloc[24:, other.columns.get_indexer(["spot"])] += 500
    other[["cooling", "hot"]] *= 1.5
    state = State(200.0, 20.0)
    a, b = (controllers.rolling(controllers.Context.of(SITE, z), 24, 4)(10, state)
            for z in (x, other))
    assert a == b


def test_tuning_picks_the_cheapest_setting_of_every_rule() -> None:
    x = _year(4, "2025-03-29")                             # both half-years
    table = ladder.tune(SITE, x)
    best = ladder.chosen(table)
    assert set(best) == set(ladder.RULES)
    for rule, settings in best.items():
        own = table[table["controller"] == rule]
        cost = controllers.run(SITE, x, ladder.RULES[rule], settings)["cost_eur"].sum()
        assert cost == pytest.approx(own["cost_eur"].min())


def test_yearly_difference_and_its_interval() -> None:
    x = _year(70, "2025-04-07")
    base = pd.DataFrame({"cost_eur": 1.0}, x.index)
    better = base.assign(cost_eur=0.9)
    saved, low, high = ladder.yearly_difference(better, base)
    assert (saved, low, high) == pytest.approx((168.0, 168.0, 168.0))     # the same every week
    noise = np.random.default_rng(0).normal(0, 1, len(x))
    _, low, high = ladder.yearly_difference(base.assign(cost_eur=1 + noise), base)
    assert low < 0 < high


def test_cheapest_block_may_cross_midnight() -> None:
    x = _year(3)
    hour = x.index.tz_convert(year.ZONE).hour
    x["spot"] = np.where((hour >= 22) | (hour < 2), 10.0, 100.0)
    summer = x.set_axis(x.index + pd.Timedelta(days=112))                 # clocks have changed
    both = pd.concat([x, summer])
    assert ladder.cheapest_starts(both, 4) == (22, 23)


def test_a_reserve_keeps_heat_in_the_tank() -> None:
    x = _year(2)
    args = (SITE, State(300.0, 20.0), x["spot"].to_numpy() + SITE.surcharge,
            *(x[c].to_numpy() for c in ("cooling", "hot", "outdoor")), 0.0)
    without, kept = (planner.plan(*args, exact_hours=12, reserve=r) for r in (0.0, 150.0))
    assert without["hot"].min() < 50 and kept["hot"].min() > 149
    assert kept["cost"] > without["cost"]
