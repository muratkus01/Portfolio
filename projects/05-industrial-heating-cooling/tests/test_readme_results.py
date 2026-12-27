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
            f"quarter-hour comes out up to {quarter['peak_error_max'].max():.0f} % too high") in TEXT
