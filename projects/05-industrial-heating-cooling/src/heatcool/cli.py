"""Command line for the README's tables.

    python -m heatcool.cli quality       measured loads and what is wrong in them
    python -m heatcool.cli components    chiller, heat pump and tank against published curves
    python -m heatcool.cli tuning        settings of the controllers, chosen on 2024
    python -m heatcool.cli operation     controllers from fixed setpoint to perfect foresight
    python -m heatcool.cli boiler        setpoint and rolling plan without the electric boiler
    python -m heatcool.cli peak          demand charge and a limit on the electricity
    python -m heatcool.cli sizes         the same for other tanks and electricity tariffs
"""
from __future__ import annotations

import argparse
import ast
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import chillers, components, faults, ladder, peak, quality, validation
from .controllers import run_years
from .dairy import CIRCUITS, HOT_WATER, WEEKS, download, load
from .plant import Site
from .year import DEMAND, ZONE, build

REPORTS = Path(__file__).resolve().parents[2] / "reports"
REFERENCE_DAYS = 3                        # of each week; the other four are checked
LENGTHS = {"1 hour": 60, "6 hours": 360, "24 hours": 1440}
TRIES = 100
SAMPLING = (5, 15, 30, 60)                # minutes between two readings
WATER_KWH = 4.186 / 3600                  # per kg and K
CONDENSER_OUT, HOT_WATER_C = 35.0, 65.0   # deg C; the first is assumed, the second the record's


def _write(out: Path, name: str, table: pd.DataFrame) -> None:
    table.to_csv(out / f"{name}.csv")
    print(f"\n{name}\n{table.round(3).to_string()}")


def units(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """What the loads imply about the flows' units, and how far apart the real readings are."""
    rows = {}
    for week, x in frames.items():
        for name, c in CIRCUITS.items():
            rows[(week, name)] = {"heat_per_flow": quality.heat_per_flow(x, c),
                                  "minutes_between_readings": quality.spacing(x[c.warm])}
        for name, (flow, kw) in HOT_WATER.items():
            per_kg = float((x[kw] / x[flow])[x[flow] > 0].median())
            rows[(week, name)] = {"heat_per_flow": per_kg,
                                  "implied_temperature_drop_k": per_kg / WATER_KWH,
                                  "minutes_between_readings": quality.spacing(x[flow])}
    return pd.DataFrame(rows).T.rename_axis(["week", "circuit"])


def findings(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Minutes each check objects to on the four days after the reference days."""
    rows = {}
    for week, x in frames.items():
        reference, rest = _split(x)
        for name, c in CIRCUITS.items():
            bad = quality.check(rest, c, quality.Limits.learn(reference, c))
            rows[(week, name)] = {**bad.sum(), "any": bad.any(axis=1).sum(), "minutes": len(rest)}
    return pd.DataFrame(rows).T.astype(int).rename_axis(["week", "circuit"])


def whole_week(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Facts about the raw weeks that need no reference days."""
    rows = {}
    for week, x in frames.items():
        for name, c in CIRCUITS.items():
            kw = x[c.load]
            rows[(week, name)] = {
                "missing_minutes": quality.missing_minutes(x.index) + kw.isna().sum(),
                "negative_load_minutes": (kw < 0).sum(),
                "negative_flow_minutes": (x[c.flow] < 0).sum(),
                "mean_kw": kw.mean(), "highest_kw": kw.max(),
                "energy_lost_to_negative_loads": -kw.clip(upper=0).sum() / kw.clip(lower=0).sum()}
        for name, (flow, kw) in HOT_WATER.items():
            rows[(week, name)] = {
                "missing_minutes": quality.missing_minutes(x.index) + x[kw].isna().sum(),
                "negative_load_minutes": (x[kw] < 0).sum(),
                "negative_flow_minutes": (x[flow] < 0).sum(),
                "mean_kw": x[kw].mean(), "highest_kw": x[kw].max(),
                "energy_lost_to_negative_loads":
                    -x[kw].clip(upper=0).sum() / x[kw].clip(lower=0).sum()}
    return pd.DataFrame(rows).T.rename_axis(["week", "circuit"])


def injected(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Share of injected faults found, by kind and length, over both circuits and weeks."""
    jobs = [(week, x, name) for week, x in frames.items() for name in CIRCUITS]
    with ProcessPoolExecutor(len(jobs)) as pool:
        return pd.concat(pool.map(_injected, *zip(*jobs)), ignore_index=True)


def _injected(week: str, x: pd.DataFrame, name: str) -> pd.DataFrame:
    c, (reference, rest) = CIRCUITS[name], _split(x)
    limits = quality.Limits.learn(reference, c)
    rows = [(own_meter, fault, length, week, name,
             *faults.found(rest, c, limits, fault, minutes, own_meter, TRIES))
            for own_meter in (True, False)
            for fault in faults.FAULTS for length, minutes in LENGTHS.items()]
    return pd.DataFrame(rows, columns=["load_from_own_meter", "fault", "length", "week",
                                       "circuit", "found", "median_energy_error"])


def offsets(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """How much of the cooling energy one kelvin of sensor error makes up."""
    rows = {}
    for week, x in frames.items():
        for name, c in CIRCUITS.items():
            per_k = quality.heat_per_flow(x, c) * x[c.flow].mean()
            flowing = x[c.flow] > 0.1 * x[c.flow].max()
            rows[(week, name)] = {
                "median_spread_k": (x[c.warm] - x[c.cold])[flowing].median(),
                "kw_per_k": per_k, "mean_kw": x[c.load].mean(),
                "error_per_k": per_k / x[c.load].mean()}
    return pd.DataFrame(rows).T.rename_axis(["week", "circuit"])


def sampled(x: pd.DataFrame, every: int, first: int) -> pd.DataFrame:
    """The frame as if it had been read every n minutes and filled with straight lines."""
    sparse = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    sparse.iloc[first::every] = x.iloc[first::every]
    return sparse.interpolate(limit_area="inside")


def sampling(x: pd.DataFrame) -> pd.DataFrame:
    """Error in energy and quarter-hour peak of the minute-by-minute summer week, by sampling."""
    rows = []
    for every in SAMPLING:
        for first in range(every):
            y = sampled(x, every, first)
            loads = {name: (quality.cooling_load(y, c, quality.heat_per_flow(x, c)),
                            quality.cooling_load(x, c, quality.heat_per_flow(x, c)))
                     for name, c in CIRCUITS.items()}
            loads |= {name: (y[kw], x[kw]) for name, (_, kw) in HOT_WATER.items()}
            for name, (seen, true) in loads.items():
                true = true[seen.notna()]
                seen = seen.dropna()
                peak = seen.resample("15min").mean().max() / true.resample("15min").mean().max()
                rows.append((every, name, seen.sum() / true.sum() - 1, peak - 1))
    runs = pd.DataFrame(rows, columns=["minutes_between_readings", "circuit", "energy", "peak"])
    by = runs.groupby(["circuit", "minutes_between_readings"], sort=False)
    return pd.DataFrame({f"{what}_error_{how}": getattr(by[what], how)()
                         for what in ("energy", "peak") for how in ("min", "median", "max")})


def _split(x: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    end = x.index[0].normalize() + pd.Timedelta(days=REFERENCE_DAYS)
    return x[x.index < end], x[x.index >= end]


def quality_study(out: Path) -> None:
    download()
    frames = {week: load(week) for week in WEEKS}
    _write(out, "units", units(frames))
    _write(out, "whole_week", whole_week(frames))
    _write(out, "findings", findings(frames))
    _write(out, "offsets", offsets(frames))
    _write(out, "sampling", sampling(frames["summer"]))
    runs = injected(frames)
    runs.to_csv(out / "injected_faults_runs.csv", index=False)
    _write(out, "injected_faults", runs.groupby(
        ["load_from_own_meter", "fault", "length"], sort=False)[
            ["found", "median_energy_error"]].mean())
    kw = [c.load for c in CIRCUITS.values()] + [kw for _, kw in HOT_WATER.values()]
    hourly = pd.concat({w: x[kw].resample("1h").mean() for w, x in frames.items()},
                       names=["week"]).round(3)
    hourly.to_csv(out / "loads_hourly.csv")


def operating_points(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """COP where this project needs it. The glycol temperatures are the measured ones."""
    points = {f"chiller, glycol of the {week} week": (glycol_back(x), CONDENSER_OUT, 1)
              for week, x in frames.items()}
    points["chiller, chilled water back at 12"] = (12.0, CONDENSER_OUT, 1)
    points["heat pump on the condenser's water"] = (CONDENSER_OUT, HOT_WATER_C, 0)
    points["heat pump on cold water at 10"] = (10.0, HOT_WATER_C, 0)
    return pd.DataFrame({name: {
        "source_in_c": source, "sink_out_c": sink, "lift_k": sink - source,
        "cop": components.heat_pump_cop(source, sink) - used_cold,
        "standard_deviation": components.SIGMA}
        for name, (source, sink, used_cold) in points.items()}).T.rename_axis("use")


def glycol_back(x: pd.DataFrame) -> float:
    """Mean temperature of the glycol coming back from both circuits, weighted by flow."""
    flow = sum(x[c.flow].sum() for c in CIRCUITS.values())
    return float(sum((x[c.flow] * x[c.warm]).sum() for c in CIRCUITS.values()) / flow)


def week_balance(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Could the chillers' waste heat make the hot water? Weekly means in kW, full-load COPs."""
    rows = {}
    for week, x in frames.items():
        cooling = float(sum(x[c.load].mean() for c in CIRCUITS.values()))
        demand = float(x[DEMAND].mean().sum())
        cold = components.chiller_cop(glycol_back(x), CONDENSER_OUT)
        lift = components.heat_pump_cop(CONDENSER_OUT, HOT_WATER_C)
        waste = cooling * (1 + 1 / cold)
        rows[week] = {"cooling_kw": cooling, "chiller_electricity_kw": cooling / cold,
                      "waste_heat_kw": waste, "hot_water_kw": demand,
                      "heat_pump_electricity_kw": demand / lift,
                      "waste_heat_needed_kw": demand * (1 - 1 / lift),
                      "share_of_waste_heat_needed": demand * (1 - 1 / lift) / waste}
    return pd.DataFrame(rows).T.rename_axis("week")


def components_study(out: Path) -> None:
    download()
    chillers.download()
    machines = chillers.read()
    kinds = {k: [m for m in machines if m.kind == k] for k in ("Screw", "Centrifugal")}
    both = kinds["Screw"] + kinds["Centrifugal"]
    _write(out, "chiller_temperature", validation.summary(
        validation.temperature_errors(both), ["kind", "model"]))
    part = pd.concat([validation.part_load_errors(group) for group in kinds.values()])
    table = validation.summary(part, ["kind", "model"])
    table["standby"] = part.groupby(["kind", "model"], sort=False)["standby"].mean()
    _write(out, "chiller_part_load", table)
    lines = {k: validation.fit_standby(group) for k, group in kinds.items()}
    _write(out, "part_load_line", pd.DataFrame({
        "standby": lines, "median_lowest_load": {
            k: float(np.median([m.lowest for m in group])) for k, group in kinds.items()}})
        .rename_axis("kind"))
    _write(out, "tank_loss", validation.tank_losses())
    tanks = [components.Tank(v) for v in (2.0, 10.0, 50.0)]
    _write(out, "tank_decay", pd.DataFrame({
        "loss_w_per_k": [t.loss_w_per_k for t in tanks],
        "lost_per_day": [1 - (1 - t.decay_per_hour()) ** 24 for t in tanks]},
        index=pd.Index([t.volume_m3 for t in tanks], name="volume_m3")))
    frames = {week: load(week) for week in WEEKS}
    _write(out, "operating_points", operating_points(frames))
    _write(out, "week_balance", week_balance(frames))


def tuning_study(out: Path) -> None:
    download()
    site, x = Site(), build(ladder.TUNING)
    _write(out, "tuning_rules", ladder.tune(site, x).set_index("controller"))
    _write(out, "tuning_planner", ladder.tune_planner(site, x).set_index("controller"))


def _tuned(out: Path) -> dict[str, dict]:
    """The settings chosen on 2024, as committed."""
    rules = pd.read_csv(out / "tuning_rules.csv")
    rules["starts"] = [ast.literal_eval(v) if isinstance(v, str) else v for v in rules["starts"]]
    return ladder.chosen(rules) | ladder.planner_settings(pd.read_csv(out / "tuning_planner.csv"))


def operation_study(out: Path) -> None:
    settings = _tuned(out)
    site, x = Site(), build(ladder.TEST)
    logs = run_years(ladder.jobs(site, x, settings), ladder.WORKERS)
    _write(out, "ladder", ladder.ladder(logs))
    month = x.index.tz_convert(ZONE).month
    _write(out, "monthly", pd.DataFrame(
        {name: log["cost_eur"].groupby(month).sum() for name, log in logs.items()})
        .rename_axis("month"))


def boiler_study(out: Path) -> None:
    _write(out, "without_electric_boiler", ladder.without_electric_boiler(
        Site(), build(ladder.TEST), _tuned(out)))


def peak_study(out: Path) -> None:
    settings, tables = _tuned(REPORTS / "operation"), {}
    for year in (ladder.TUNING, ladder.TEST):
        tables[year] = peak.limits(Site(), build(year), settings)
        _write(out, f"limits_{year}", tables[year].set_index(["controller", "limit_kw"]))
    _write(out, "demand_charge", peak.compare(tables[ladder.TUNING], tables[ladder.TEST])
           .set_index(["charge_eur_per_kw", "controller", "limit"]))
    loads = [c.load for c in CIRCUITS.values()]
    _write(out, "quarter_hours", pd.DataFrame(
        {week: peak.quarter_hours(load(week), loads) for week in WEEKS}).T.rename_axis("week"))


def sizes_study(out: Path) -> None:
    settings = _tuned(out)
    table = ladder.sensitivity(Site(), build(ladder.TEST), settings)
    _write(out, "sizes", table.set_index(["changed", "value", "controller"]))


STUDIES = {"quality": (quality_study, "data_quality"),
           "tuning": (tuning_study, "operation"),
           "operation": (operation_study, "operation"),
           "boiler": (boiler_study, "operation"),
           "peak": (peak_study, "peak"),
           "sizes": (sizes_study, "operation"),
           "components": (components_study, "components")}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("--out", type=Path, help="default: this project's reports folder")
    parser.add_argument("--workers", type=int, default=ladder.WORKERS,
                        help="processes for the planned years")
    args = parser.parse_args()
    ladder.WORKERS = args.workers
    study, folder = STUDIES[args.study]
    out = args.out or REPORTS / folder
    out.mkdir(parents=True, exist_ok=True)
    study(out)


if __name__ == "__main__":
    main()
