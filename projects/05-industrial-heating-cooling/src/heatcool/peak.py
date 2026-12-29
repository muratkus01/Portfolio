"""Work package 6: what a demand charge changes, and what a limit on the electricity is worth.

A demand charge is paid once a year on the highest load. The limit is a setting of the site's
load control (`plant.operate`), so the cost of energy and the highest hour are simulated once per
limit, and every demand charge can be put on top afterwards.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from . import ladder
from .controllers import run_years
from .ladder import BASE, ROLLING, RULES, WITHOUT, total
from .plant import Site

CHARGES = (0.0, 50.0, 100.0, 150.0, 181.32)     # EUR per kW and year
REAL_CHARGE = 181.32                            # EAM Netz 2025, medium to low voltage
LIMITS = (50.0, 55.0, 60.0, 65.0, 70.0, 75.0, 80.0, np.inf)       # kW
PLAN_LIMITS = (55.0, 60.0, 65.0)                                  # minutes each
CHEAP = "cheapest hours of the day"
RESERVED = "rolling plan with a cold reserve"
COLD_RESERVE = 0.5                              # of the cold tank, as the simple rules keep


def limits(site: Site, x: pd.DataFrame, settings: dict[str, dict]) -> pd.DataFrame:
    """Energy cost and highest hour of one year for every controller and limit."""
    site = replace(site, electric_boiler_kw=0.0)
    names = {WITHOUT: ("gas_only", {}), BASE: (RULES[BASE], settings[BASE]),
             CHEAP: (RULES[CHEAP], settings[CHEAP])}
    plan = settings[ROLLING]
    todo = {(name, limit): (replace(site, limit_kw=limit), x, *how)
            for name, how in names.items() for limit in LIMITS}
    todo[ROLLING, np.inf] = (site, x, "rolling", plan)
    for limit in PLAN_LIMITS:
        changed = replace(site, limit_kw=limit)
        todo[ROLLING, limit] = (changed, x, "rolling", plan)
        todo[RESERVED, limit] = (changed, x, "rolling", plan | {"cold_reserve": COLD_RESERVE})
    logs = run_years(todo, ladder.WORKERS)
    logs[RESERVED, np.inf] = logs[ROLLING, np.inf]
    keep = ("cost_eur", "peak_kw", "electricity_mwh", "gas_mwh", "co2_t", "not_served_kwh")
    return pd.DataFrame([{"controller": name, "limit_kw": limit}
                         | {k: v for k, v in total(log).items() if k in keep}
                         for (name, limit), log in logs.items()])


def with_charge(table: pd.DataFrame, charge: float) -> pd.Series:
    return table["cost_eur"] + charge * table["peak_kw"]


def compare(tuning: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Cost of the test year for every demand charge, with three ways to set the limit.

    None at all, the one that was cheapest in the tuning year, and the one that turns out to be
    cheapest in the test year itself, which nobody can know beforehand.
    """
    rows = []
    for charge in CHARGES:
        for name, now in test.groupby("controller", sort=False):
            before = tuning[tuning["controller"] == name]
            picks = {"no limit": np.inf,
                     "chosen on 2024": before.loc[with_charge(before, charge).idxmin(),
                                                  "limit_kw"],
                     "best in hindsight": now.loc[with_charge(now, charge).idxmin(), "limit_kw"]}
            for how, limit in picks.items():
                row = now[now["limit_kw"] == limit].iloc[0]
                rows.append({"charge_eur_per_kw": charge, "controller": name, "limit": how,
                             "limit_kw": limit, "peak_kw": row["peak_kw"],
                             "energy_eur": row["cost_eur"],
                             "peak_eur": charge * row["peak_kw"],
                             "cost_eur": row["cost_eur"] + charge * row["peak_kw"]})
    return pd.DataFrame(rows)


def quarter_hours(week: pd.DataFrame, loads: list[str]) -> dict[str, float]:
    """How much the highest quarter-hour of the cooling load lies above the highest hour."""
    cooling = week[loads].sum(axis=1)
    hour, quarter = (cooling.resample(step).mean().max() for step in ("h", "15min"))
    return {"highest_hour_kw": hour, "highest_quarter_hour_kw": quarter,
            "ratio": quarter / hour}
