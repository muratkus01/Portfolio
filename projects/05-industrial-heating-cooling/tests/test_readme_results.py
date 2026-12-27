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
