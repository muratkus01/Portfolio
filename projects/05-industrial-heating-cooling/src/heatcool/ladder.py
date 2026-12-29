"""The studies of work package 4: rules tuned on 2024, every controller compared on 2025."""
from __future__ import annotations

from dataclasses import replace
from itertools import product

import numpy as np
import pandas as pd

from .controllers import run, run_years
from .plant import Site
from .year import ZONE

TUNING, TEST = 2024, 2025
WORKERS = 12
BASE = "fixed setpoint"
RULES = {BASE: "setpoint", "fixed time window": "window",
         "cheapest hours of the day": "cheap_hours"}
ROLLING = "rolling plan"
PLANNERS = {ROLLING: "rolling", "rolling plan, loads known": "rolling",
            "perfect foresight": "foresight"}
TUNING_MONTHS = (2, 5, 8, 11)           # for the rolling plan, which takes minutes per year
WITHOUT = "gas boiler, no heat pump"


def cheapest_starts(x: pd.DataFrame, hours: int) -> tuple[int, int]:
    """Start of the cheapest block of the mean day, for the winter and the summer half-year."""
    local = x.index.tz_convert(ZONE)
    summer = (local.month >= 4) & (local.month <= 9)
    out = []
    for half in (~summer, summer):
        day = x["spot"][half].groupby(local.hour[half]).mean().to_numpy()
        block = [np.roll(day, -start)[:hours].mean() for start in range(24)]
        out.append(int(np.argmin(block)))
    return out[0], out[1]


def candidates(x: pd.DataFrame) -> list[tuple[str, dict]]:
    """The settings tried for every rule."""
    out = [(BASE, {"low": low, "high": high}) for low, high in product(
        (0.2, 0.35, 0.5, 0.7), (0.5, 0.7, 0.9)) if high - low >= 0.15]
    out += [("fixed time window", {"starts": cheapest_starts(x, h), "hours": h, "floor": f})
            for h, f in product((4, 6, 8, 10), (0.1, 0.2, 0.3, 0.4, 0.5))]
    out += [("cheapest hours of the day", {"hours": h, "floor": f})
            for h, f in product((6, 8, 10, 14), (0.1, 0.2, 0.3, 0.4, 0.5))]
    return out


def tune(site: Site, x: pd.DataFrame) -> pd.DataFrame:
    """Yearly cost of every setting; `chosen` marks the cheapest one of each rule."""
    rows = [{"controller": rule, **settings,
             "cost_eur": run(site, x, RULES[rule], settings)["cost_eur"].sum()}
            for rule, settings in candidates(x)]
    table = pd.DataFrame(rows)
    table["chosen"] = table["cost_eur"] == table.groupby("controller")["cost_eur"].transform("min")
    return table


def chosen(table: pd.DataFrame) -> dict[str, dict]:
    """The settings of the cheapest candidate of each rule."""
    out = {}
    for _, row in table[table["chosen"]].iterrows():
        settings = row.drop(["controller", "cost_eur", "chosen"]).dropna().to_dict()
        if "hours" in settings:
            settings["hours"] = int(settings["hours"])
        out[row["controller"]] = settings
    return out


def tune_planner(site: Site, x: pd.DataFrame) -> pd.DataFrame:
    """The rolling plan's reserve and horizon, on four months."""
    x = x[x.index.tz_convert(ZONE).month.isin(TUNING_MONTHS)]
    tries = [{"horizon": 24, "reserve": r} for r in (0.0, 0.1, 0.2, 0.3)]
    tries += [{"horizon": 36, "reserve": 0.2}]
    logs = run_years({k: (site, x, "rolling", s) for k, s in enumerate(tries)}, WORKERS)
    table = pd.DataFrame([{"controller": ROLLING, **s, "cost_eur": logs[k]["cost_eur"].sum(),
                           "gas_mwh": logs[k]["gas"].sum() / 1000} for k, s in enumerate(tries)])
    table["chosen"] = table["cost_eur"] == table["cost_eur"].min()
    return table


def planner_settings(table: pd.DataFrame) -> dict[str, dict]:
    best = table[table["chosen"]].iloc[0]
    rolling = {"horizon": int(best["horizon"]), "reserve": float(best["reserve"])}
    # with known loads there is nothing to keep a reserve for
    return {ROLLING: rolling,
            "rolling plan, loads known": rolling | {"reserve": 0.0, "loads_known": True},
            "perfect foresight": {}}


def jobs(site: Site, x: pd.DataFrame, settings: dict[str, dict],
         planners: tuple[str, ...] = tuple(PLANNERS)) -> dict[str, tuple]:
    out = {WITHOUT: (site, x, "gas_only", {})}
    out |= {rule: (site, x, RULES[rule], settings[rule]) for rule in RULES}
    return out | {name: (site, x, PLANNERS[name], settings[name]) for name in planners}


def total(log: pd.DataFrame) -> dict[str, float]:
    heat = log["heat_pump"] + log["electric"] + log["gas_heat"]
    return {
        "cost_eur": log["cost_eur"].sum(), "electricity_eur": log["electricity_eur"].sum(),
        "gas_eur": log["gas_eur"].sum(), "starts_eur": log["starts_eur"].sum(),
        "electricity_mwh": log["electricity"].sum() / 1000, "gas_mwh": log["gas"].sum() / 1000,
        "co2_t": log["co2_kg"].sum() / 1000, "peak_kw": log["electricity"].max(),
        "heat_pump_share": log["heat_pump"].sum() / heat.sum(),
        "not_served_kwh": log["warm"].sum() + log["short"].sum()}


def yearly_difference(log: pd.DataFrame, base: pd.DataFrame, column: str = "cost_eur",
                      tries: int = 10_000, seed: int = 0) -> tuple[float, float, float]:
    """Saving against `base` over the year and its 95 % interval from resampled weeks."""
    daily = (base[column] - log[column]).groupby(log.index.tz_convert(ZONE).date).sum()
    weeks = daily.to_numpy()[:len(daily) // 7 * 7].reshape(-1, 7).sum(axis=1)
    rng = np.random.default_rng(seed)
    means = weeks[rng.integers(0, len(weeks), (tries, len(weeks)))].mean(axis=1)
    low, high = np.quantile(means, (0.025, 0.975)) * len(daily) / 7
    return float(daily.sum()), float(low), float(high)


def ladder(logs: dict[str, pd.DataFrame]) -> pd.DataFrame:
    rows = {}
    for name, log in logs.items():
        saved, low, high = yearly_difference(log, logs[BASE])
        rows[name] = total(log) | {"saved_eur": saved, "saved_low": low, "saved_high": high,
                                   "saved_co2_t": (logs[BASE]["co2_kg"].sum()
                                                   - log["co2_kg"].sum()) / 1000}
    return pd.DataFrame(rows).T.rename_axis("controller")


def without_electric_boiler(site: Site, x: pd.DataFrame,
                            settings: dict[str, dict]) -> pd.DataFrame:
    """Setpoint and rolling plan on a site that has only the heat pump and the gas boiler."""
    todo = jobs(replace(site, electric_boiler_kw=0.0), x, settings, (ROLLING,))
    return ladder(run_years({k: todo[k] for k in (BASE, ROLLING)}, WORKERS))


def variants(site: Site) -> dict[tuple[str, float], Site]:
    """One thing changed at a time."""
    out = {("surcharge", v): replace(site, surcharge=v) for v in (30.0, 60.0, 120.0)}
    out |= {("hot_tank_m3", v): replace(site, hot_tank_m3=v) for v in (2.0, 5.0, 10.0, 20.0, 40.0)}
    return out | {("cold_tank_m3", v): replace(site, cold_tank_m3=v) for v in (5.0, 20.0, 80.0)}


def sensitivity(site: Site, x: pd.DataFrame, settings: dict[str, dict],
                planner: str = ROLLING) -> pd.DataFrame:
    """Setpoint, price rule and a planner for every variant, with the settings of the base case."""
    wanted = (BASE, "cheapest hours of the day", planner)
    todo, same = {}, {}
    for key, changed in variants(site).items():
        first = next((k for k, s in same.items() if s == changed), None)
        same.setdefault(key, changed)
        if first is None:
            for name, job in jobs(changed, x, settings, (planner,)).items():
                if name in wanted:
                    todo[(*key, name)] = job
    logs = run_years(todo, WORKERS)
    rows = []
    for key, changed in variants(site).items():
        source = next(k for k, s in same.items() if s == changed)
        for name in wanted:
            log = logs[(*source, name)]
            saved, low, high = yearly_difference(log, logs[(*source, BASE)])
            rows.append({"changed": key[0], "value": key[1], "controller": name}
                        | {k: v for k, v in total(log).items() if k in (
                            "cost_eur", "co2_t", "heat_pump_share", "gas_mwh")}
                        | {"saved_eur": saved, "saved_low": low, "saved_high": high})
    return pd.DataFrame(rows)
