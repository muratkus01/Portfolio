"""Every number in the README comes from a committed table."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/data_quality"
TEXT = " ".join((ROOT / "README.md").read_text(encoding="utf-8").replace("**", "").split())
COOLING = ["process cooling", "air conditioning and cold rooms"]
PLACE = ["week", "circuit"]


def _csv(name: str, *index: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS / f"{name}.csv").set_index(list(index))


def _label(name: str) -> str:
    return name[0].upper() + name[1:]


def _percent(x: float) -> str:
    return "n/a" if pd.isna(x) else f"{100 * x:.0f} %"


def test_load_table() -> None:
    w = _csv("whole_week", *PLACE)
    for name in w.index.get_level_values("circuit").unique():
        cells = [f"{w.loc[(k, name), 'mean_kw']:.1f} | {w.loc[(k, name), 'highest_kw']:.0f}"
                 for k in ("winter", "summer")]
        assert f"| {_label(name)} | {' | '.join(cells)} |" in TEXT
    hourly = pd.read_csv(REPORTS / "loads_hourly.csv")
    assert hourly.groupby("week").size().to_dict() == {"summer": 168, "winter": 168}
    mean = hourly.groupby("week")["process_kw"].mean()
    for week, value in mean.items():
        assert value == pytest.approx(w.loc[(week, "process cooling"), "mean_kw"], abs=0.01)


def test_what_is_wrong_in_the_files() -> None:
    w, u, f = _csv("whole_week", *PLACE), _csv("units", *PLACE), _csv("findings", *PLACE)
    for week, gap in (("winter", 15), ("summer", 1)):
        assert (u.loc[week]["minutes_between_readings"] == gap).all()
        assert (u.loc[week].loc[COOLING, "heat_per_flow"].round(2) == 1.07).all()
    drop = u["implied_temperature_drop_k"].dropna()
    assert (drop.drop(("summer", "surplus")).round(1) == 54.5).all()
    cold = w.loc[("winter", "process cooling")]
    assert (f"in {cold['negative_load_minutes']:.0f} of 10,080 minutes. That is "
            f"{100 * cold['energy_lost_to_negative_loads']:.1f} % of its energy") in TEXT
    assert w["negative_flow_minutes"].astype(bool).sum() == 1
    cip = w.loc[("summer", "cleaning in place"), "negative_flow_minutes"]
    assert f"below zero in {cip:.0f} minutes of the summer week" in TEXT
    assert (w["missing_minutes"] == 0).all() and (f["minutes"] == 5760).all()
    any_ = {k: [f.loc[(k, c), "any"] for c in COOLING] for k in ("winter", "summer")}
    assert (f"object to {any_['winter'][0]} and {any_['winter'][1]} of 5,760 minutes in winter "
            f"and to {any_['summer'][0]} and {any_['summer'][1]} in summer") in TEXT


def test_fault_table() -> None:
    names = ["load_from_own_meter", "fault", "length"]
    t = _csv("injected_faults", *names)
    runs = pd.read_csv(REPORTS / "injected_faults_runs.csv")
    again = runs.groupby(names)[["found", "median_energy_error"]].mean()
    pd.testing.assert_frame_equal(again.sort_index(), t.sort_index())
    for fault in t.index.get_level_values("fault").unique():
        cells = [_percent(t.loc[(own, fault, length), "found"])
                 for own in (True, False) for length in ("1 hour", "24 hours")]
        wrong = _percent(t.loc[(True, fault, "24 hours"), "median_energy_error"])
        assert f"| {_label(fault)} | {' | '.join(cells)} | {wrong} |" in TEXT
    unit = t.xs("flow in the wrong unit", level="fault")
    assert (unit.loc[False]["found"] == 0).all()
    day = unit.loc[(True, "24 hours")]
    assert (f"falsifies {_percent(day['median_energy_error'])} of the energy and is never found "
            f"that way. With a separate heat meter, {_percent(day['found'])} of such") in TEXT


def test_offset_table() -> None:
    t = _csv("offsets", *PLACE)
    for (week, name), r in t.iterrows():
        assert (f"| {_label(week)} | {_label(name)} | {r['median_spread_k']:.1f} | "
                f"{r['mean_kw']:.1f} | {r['kw_per_k']:.1f} | "
                f"{100 * r['error_per_k']:.0f} % |") in TEXT
    spread, error = t["median_spread_k"], 100 * t["error_per_k"]
    assert (f"warms up by only {spread.min():.1f} to {spread.max():.1f} K, so one kelvin changes "
            f"the cooling energy by {error.min():.0f} to {error.max():.0f} %") in TEXT


def test_sampling_table() -> None:
    t = 100 * _csv("sampling", "circuit", "minutes_between_readings")
    for name in t.index.get_level_values("circuit").unique():
        cells = [f"{t.loc[(name, m), f'{what}_error_min']:.1f} to "
                 f"{t.loc[(name, m), f'{what}_error_max']:.1f} %"
                 for what in ("energy", "peak") for m in (15, 60)]
        assert f"| {_label(name)} | {' | '.join(cells)} |" in TEXT
    quarter = t.xs(15, level="minutes_between_readings")
    energy = quarter[["energy_error_min", "energy_error_max"]].abs().max(axis=1)
    assert (f"cooling energy is off by at most {energy[COOLING].max():.0f} % and that of any "
            f"hot-water flow by at most {energy.drop(COOLING).max():.0f} %. The highest "
            "quarter-hour comes out up to "
            f"{quarter['peak_error_max'].max():.0f} % too high") in TEXT


COMPONENTS = ROOT / "reports/components"


def _part(name: str, *index: str) -> pd.DataFrame:
    return pd.read_csv(COMPONENTS / f"{name}.csv").set_index(list(index))


def _tenth(x: float) -> str:
    return f"{100 * x:.1f} %"


def test_chiller_tables() -> None:
    heat, part = _part("chiller_temperature", "kind", "model"), _part("chiller_part_load",
                                                                      "kind", "model")
    for table in (heat, part):
        assert len(table) == (8 if table is heat else 6)
        for (kind, model), r in table.iterrows():
            assert (f"| {kind} | {_label(model)} | {_tenth(r['median_size'])} | "
                    f"{_tenth(r['size_90_percent_stay_below'])} | "
                    f"{_tenth(r['mean_error'])} |") in TEXT
    assert (heat.groupby("kind")[["machines", "points"]].nunique() == 1).all().all()
    screw, turbo = (heat.loc[(k, "formula as published")] for k in ("Screw", "Centrifugal"))
    all_ = part.groupby("kind")["machines"].first()
    assert (f"{screw['machines']:.0f} screw chillers with {screw['points']:.0f} points and "
            f"{turbo['machines']:.0f} centrifugal ones with {turbo['points']:,.0f}.") in TEXT
    assert (f"{all_['Screw'] - screw['machines']:.0f} screw and "
            f"{all_['Centrifugal'] - turbo['machines']:.0f} centrifugal ones") in TEXT


def test_chiller_statements() -> None:
    heat = _part("chiller_temperature", "kind", "model").loc["Screw"]
    part = _part("chiller_part_load", "kind", "model").loc["Screw"]
    scaled = heat.loc["formula scaled to the nameplate"]
    raw, fixed = heat.loc["formula as published"], heat.loc["nameplate COP, no temperature"]
    assert (f"the electricity of {scaled['machines']:.0f} real screw chillers at other "
            f"temperatures with a median error of {_tenth(scaled['median_size'])}") in TEXT
    assert (f"with a median error of {_tenth(scaled['median_size'])}. A COP that ignores "
            f"temperature is off by {_tenth(fixed['median_size'])}") in TEXT
    assert (f"over the screw chillers is {_tenth(raw['mean_error'])}, but a single machine is "
            f"typically {_tenth(raw['median_size'])} better or worse") in TEXT
    line, simple = (part.loc[m] for m in ("line fitted on the other machines",
                                          "electricity proportional to load"))
    assert line["median_size"] >= simple["median_size"]       # said in the text, not hidden
    assert (f"from {_tenth(simple['size_90_percent_stay_below'])} to "
            f"{_tenth(line['size_90_percent_stay_below'])} and removes most") in TEXT
    standby = _part("part_load_line", "kind").loc["Screw", "standby"]
    assert f"a fixed part of {100 * standby:.0f} % of full power" in TEXT


def test_tank_table() -> None:
    t = _part("tank_loss", "volume_l")
    for volume, r in t.iterrows():
        assert f"| {volume:,} | {' | '.join(f'{v:.0f}' for v in r)} |" in TEXT
    assert (t["model_100_mm_w"] < t["allowed_w"]).all()
    lost = _part("tank_decay", "volume_m3").loc[10.0, "lost_per_day"]
    assert f"A tank of 10 m³ then loses {_tenth(lost)} of its heat" in TEXT


def test_operating_points_and_waste_heat() -> None:
    for use, r in _part("operating_points", "use").iterrows():
        assert (f"| {_label(use)} | {r['source_in_c']:.1f} | {r['sink_out_c']:.0f} | "
                f"{r['lift_k']:.0f} | {r['cop']:.1f} |") in TEXT
    b, loads = _part("week_balance", "week"), _csv("whole_week", *PLACE)["mean_kw"]
    for column, label in (("cooling_kw", "Cooling load, measured"),
                          ("chiller_electricity_kw", "Electricity of the chiller, model"),
                          ("waste_heat_kw", "Waste heat of the chiller, model"),
                          ("hot_water_kw", "Hot water without the surplus, from the record"),
                          ("heat_pump_electricity_kw", "Electricity of the heat pump, model"),
                          ("waste_heat_needed_kw", "Waste heat the heat pump needs, model")):
        cells = [f"{b.loc[week, column]:.1f}" for week in ("winter", "summer")]
        assert f"| {label} | {' | '.join(cells)} |" in TEXT
    for week in b.index:                                       # the balance starts at section 1
        assert b.loc[week, "cooling_kw"] == pytest.approx(loads[week][COOLING].sum())
        water = loads[week].drop([*COOLING, "surplus"]).sum()
        assert b.loc[week, "hot_water_kw"] == pytest.approx(water)
    share = 100 * b["share_of_waste_heat_needed"]
    assert (f"need {share['winter']:.0f} % of the waste heat in winter and "
            f"{share['summer']:.0f} % in summer") in TEXT
    assert (f"the dairy needs {b.loc['winter', 'cooling_kw']:.0f} kW on average in the winter "
            f"week and {b.loc['summer', 'cooling_kw']:.0f} kW in the summer week") in TEXT


OPERATION = ROOT / "reports/operation"
BASE, PLAN, KNOWN = "fixed setpoint", "rolling plan", "rolling plan, loads known"


def _run(name: str, *index: str) -> pd.DataFrame:
    return pd.read_csv(OPERATION / f"{name}.csv").set_index(list(index))


def test_ladder_table() -> None:
    t = _run("ladder", "controller")
    assert len(t) == 7 and (t["not_served_kwh"].abs() < 1e-6).all()
    for name, r in t.iterrows():
        saved = ("reference" if name == BASE else
                 f"{r['saved_eur']:,.0f} ({r['saved_low']:,.0f} to {r['saved_high']:,.0f})")
        assert (f"| {_label(name)} | {r['cost_eur']:,.0f} | {saved} | {r['co2_t']:.1f} | "
                f"{r['gas_mwh']:.1f} | {r['peak_kw']:.0f} |") in TEXT
        assert r["saved_eur"] == pytest.approx(t.loc[BASE, "cost_eur"] - r["cost_eur"])
    months = _run("monthly", "month")
    assert len(months) == 12
    assert months.sum().to_dict() == pytest.approx(t["cost_eur"].to_dict())


def test_ladder_statements() -> None:
    t = _run("ladder", "controller")
    saved, base = t["saved_eur"], t.loc[BASE]
    gas = t.loc["gas boiler, no heat pump"]
    share = 100 * -gas["saved_eur"] / gas["cost_eur"]
    assert (f"cuts the cost by {-gas['saved_eur']:,.0f} EUR or {share:.0f} % and the CO2 by "
            f"{100 * -gas['saved_co2_t'] / gas['co2_t']:.0f} %") in TEXT
    assert f"cuts the model site's energy cost by {share:.0f} %" in TEXT
    plan = 100 * saved[PLAN] / base["cost_eur"]
    assert f"Planning adds {saved[PLAN]:,.0f} EUR or {plan:.1f} %" in TEXT
    assert f"expected loads saves another {plan:.1f} %, simple price rules about 1 %" in TEXT
    rules = sorted(100 * saved[r] / base["cost_eur"] for r in (
        "fixed time window", "cheapest hours of the day"))
    assert f"Simple price rules reach {rules[0]:.1f} % to {rules[1]:.1f} %" in TEXT
    best = saved["perfect foresight"]
    assert (f"The plan wins {100 * saved[PLAN] / best:.0f} % of what perfect foresight would. "
            f"With known loads it would win {100 * saved[KNOWN] / best:.0f} %") in TEXT
    assert f"worth up to {saved[KNOWN] - saved[PLAN]:,.0f} EUR a year" in TEXT
    assert (f"misses {100 - 100 * saved[PLAN] / best:.0f} % of what perfect foresight would "
            "save. Wrong load forecasts cause "
            f"{100 * (saved[KNOWN] - saved[PLAN]) / (best - saved[PLAN]):.0f} % of") in TEXT


def test_electric_boiler() -> None:
    t = _run("ladder", "controller")
    plan, without = t.loc[PLAN], _run("without_electric_boiler", "controller").loc[PLAN]
    earned = without["cost_eur"] - plan["cost_eur"]
    assert (f"highest hour is {plan['peak_kw']:.0f} kW instead of the setpoint's "
            f"{t.loc[BASE, 'peak_kw']:.0f} kW. Without it the plan still saves "
            f"{without['saved_eur']:,.0f} EUR and peaks at {without['peak_kw']:.0f} kW") in TEXT
    limit = earned / (plan["peak_kw"] - without["peak_kw"])
    assert f"earns {earned:.0f} EUR a year, which a peak charge of more than {limit:.2f}" in TEXT


def test_sizes() -> None:
    t = _run("sizes", "changed", "value", "controller")
    names = {"surcharge": "Surcharge {:.0f} EUR/MWh", "hot_tank_m3": "Hot tank {:.0f} m³",
             "cold_tank_m3": "Cold tank {:.0f} m³"}
    as_above = {("surcharge", 60.0), ("hot_tank_m3", 10.0), ("cold_tank_m3", 20.0)}
    ladder = _run("ladder", "controller")
    for (changed, value), g in t.groupby(level=[0, 1]):
        g = g.droplevel([0, 1])
        above = (changed, value) in as_above
        assert (f"| {names[changed].format(value)}{' (as above)' if above else ''} | "
                f"{g.loc[BASE, 'cost_eur']:,.0f} | "
                f"{g.loc['cheapest hours of the day', 'saved_eur']:,.0f} | "
                f"{g.loc[PLAN, 'saved_eur']:,.0f} | "
                f"{100 * g.loc[BASE, 'heat_pump_share']:.0f} % |") in TEXT
        if above:                                   # both studies ran the same site
            assert g.loc[PLAN, "cost_eur"] == pytest.approx(ladder.loc[PLAN, "cost_eur"])

    def gain(tank: str, small: float, large: float) -> str:
        cost = t["cost_eur"].xs(PLAN, level="controller")[tank]
        return f"{cost[small] - cost[large]:,.0f} EUR"
    assert f"lowers the yearly cost by {gain('cold_tank_m3', 20.0, 80.0)}" in TEXT
    assert f"of hot water lowers it by {gain('hot_tank_m3', 10.0, 40.0)}" in TEXT
    share = 100 * t["heat_pump_share"].xs(BASE, level="controller")["hot_tank_m3"]
    assert (f"makes {share[10.0]:.0f} % of the hot water, with 2 m³ it is "
            f"{share[2.0]:.0f} %") in TEXT


def _peak(name: str, *index: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / f"reports/peak/{name}.csv").set_index(list(index))


NONE, CHOSEN, BEST = "no limit", "chosen on 2024", "best in hindsight"
RESERVED, GAS = "rolling plan with a cold reserve", "gas boiler, no heat pump"


def test_peak_table() -> None:
    t = _peak("demand_charge", "charge_eur_per_kw", "controller", "limit")
    names = t.index.get_level_values("controller").unique()
    assert len(names) == 5
    for name in names:
        free, chosen, best = (t.loc[(181.32, name, k)] for k in (NONE, CHOSEN, BEST))
        assert (f"| {_label(name)} | {free['peak_kw']:.1f} | {free['cost_eur']:,.0f} | "
                f"{chosen['limit_kw']:.0f} | {chosen['peak_kw']:.1f} | "
                f"{chosen['cost_eur']:,.0f} | {best['cost_eur']:,.0f} |") in TEXT
    cost = t["cost_eur"].unstack("controller")
    for charge in cost.index.get_level_values(0).unique():
        x = cost.loc[charge]
        heat_pump, plan = 100 * (1 - x[BASE] / x[GAS]), x[BASE] - x[PLAN]
        assert (f"| {charge:g} | {heat_pump[NONE]:.0f} % | {heat_pump[BEST]:.0f} % | "
                f"{plan[NONE]:,.0f} | {plan[BEST]:,.0f} |") in TEXT


def test_peak_study_matches_work_package_4() -> None:
    """Without a limit both studies ran the same site, and every load was served."""
    earlier = _run("without_electric_boiler", "controller")["cost_eur"]
    now = _peak("limits_2025", "controller", "limit_kw")
    for name in (BASE, PLAN):
        assert now.loc[(name, float("inf")), "cost_eur"] == pytest.approx(earlier[name])
    for year in (2024, 2025):
        assert (_peak(f"limits_{year}", "controller")["not_served_kwh"].abs() < 1e-6).all()


def test_peak_statements() -> None:
    t = _peak("demand_charge", "charge_eur_per_kw", "controller", "limit")
    top, energy = t.loc[181.32], _peak("limits_2025", "controller", "limit_kw")
    cost, none = top["cost_eur"], float("inf")
    base, plan = cost[BASE], cost[PLAN]
    assert (f"the fixed setpoint saves {base[NONE] - base[CHOSEN]:,.0f} EUR, with the best one "
            f"{base[NONE] - base[BEST]:,.0f} EUR. Planning without a limit saves "
            f"{base[NONE] - plan[NONE]:,.0f} EUR") in TEXT
    without = t["cost_eur"].loc[0.0]
    assert (f"the plan saves {base[NONE] - plan[NONE]:,.0f} EUR instead of "
            f"{without[BASE][NONE] - without[PLAN][NONE]:,.0f} EUR. A limit chosen on 2024 "
            f"lowers its cost by another {plan[NONE] - plan[CHOSEN]:,.0f} EUR") in TEXT
    free, capped = energy.loc[(PLAN, none)], energy.loc[(PLAN, 65.0)]
    extra, less = capped["cost_eur"] - free["cost_eur"], free["peak_kw"] - capped["peak_kw"]
    assert (f"from {free['peak_kw']:.1f} to {capped['peak_kw']:.1f} kW and costs {extra:.0f} EUR "
            f"a year. That pays from {extra / less:.2f} EUR per kW") in TEXT
    assert top.loc[(BASE, CHOSEN), "limit_kw"] == 55
    assert f"cooling alone took {energy.loc[(GAS, 55.0), 'peak_kw']:.1f} kW in one hour" in TEXT
    held = energy.loc[(RESERVED, 65.0)]
    assert held["peak_kw"] == pytest.approx(65)
    assert (f"costs {held['cost_eur'] - capped['cost_eur']:.0f} EUR of energy to save "
            f"{181.32 * (capped['peak_kw'] - held['peak_kw']):.0f} EUR of peak charge") in TEXT
    higher = free["peak_kw"] - energy.loc[(BASE, none), "peak_kw"]
    assert f"its highest hour is {higher:.1f} kW above the setpoint's" in TEXT
    assert f"chosen on 2024 the plan leads by {base[CHOSEN] - plan[CHOSEN]:,.0f} EUR" in TEXT
    boiler = _run("ladder", "controller").loc[PLAN]
    assert (f"would cost {181.32 * (boiler['peak_kw'] - free['peak_kw']):,.0f} EUR more at this "
            f"charge, for {free['cost_eur'] - boiler['cost_eur']:.0f} EUR a year") in TEXT
    hours = energy.xs(none, level="limit_kw").eval("1000 * electricity_mwh / peak_kw")
    assert hours[GAS] < 2500 < hours[[BASE, PLAN]].min()
    summer = _peak("quarter_hours", "week").loc["summer", "ratio"]
    assert f"cooling lies {100 * (summer - 1):.0f} % above its highest hour" in TEXT


def test_settings_were_chosen_on_2024() -> None:
    rules, planner = _run("tuning_rules", "controller"), _run("tuning_planner", "controller")
    for _, g in rules.groupby(level=0):
        assert g.loc[g["chosen"], "cost_eur"].tolist() == [g["cost_eur"].min()]
    best = planner[planner["chosen"]].iloc[0]
    assert best["horizon"] == 24 and best["reserve"] == 0.2          # "a fifth of the hot tank"
    cheap = rules.loc["cheapest hours of the day"]
    assert cheap.loc[cheap["chosen"], "hours"].tolist() == [8]
    assert "in the 8 cheapest hours of each day" in TEXT
