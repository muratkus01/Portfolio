"""The cheapest operation over the next hours as a mixed-integer programme."""
from __future__ import annotations

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix

from .plant import Orders, Site, State

NAMES = ("run", "run_kept", "run_out", "q_kept", "q_out", "cyc_kept", "cyc_out", "hp_on",
         "hp_start", "hp", "electric", "gas", "hot", "cold", "short", "warm", "under",
         "under_cold", "over")
WHOLE = ("run", "hp_on")
PENALTY = 10.0                          # EUR/kWh for load that is not served
BELOW_RESERVE = 0.05                    # EUR per kWh and hour below the reserve
OVER_LIMIT = 20.0                       # EUR per kW of the plan's highest hour above the limit


def plan(site: Site, state: State, tariff: np.ndarray, cooling: np.ndarray, hot: np.ndarray,
         outdoor: np.ndarray, heat_value: float, gap: float = 1e-3,
         exact_hours: int | None = None,
         reserve: float = 0.0, cold_reserve: float = 0.0) -> dict[str, np.ndarray]:
    """Plan for known or expected loads; `tariff` in EUR/MWh, everything else in kW and kWh.

    `heat_value` is what a kWh of heat left in the hot tank at the end is worth, in EUR. After
    `exact_hours` machines may be partly on, which solves faster; by then a new plan is made.
    `reserve` and `cold_reserve` are what the plan keeps in the tanks, in kWh, against a wrong
    load forecast.
    The chiller may change its mode within an hour, so `run` splits into two shares.
    """
    n = len(tariff)
    at = {name: np.arange(n) + i * n for i, name in enumerate(NAMES)}
    size, now, eye = n * len(NAMES), tariff / 1000, np.arange(n)
    c, low, high = np.zeros(size), np.zeros(size), np.full(size, np.inf)
    whole = np.zeros(size)
    for name in (*WHOLE, "hp_start"):
        high[at[name]] = 1
    for name in WHOLE:
        whole[at[name][:exact_hours]] = 1
    line, pump = site.chiller_line, site.heat_pump_line
    full = dict(zip(("kept", "out"), site.chiller_full_kw(outdoor)))
    cycling = (line.standby + (1 - line.standby) * line.lowest) / (line.lowest * site.chiller_kw)
    per_on = {m: line.standby * full[m] for m in full}
    per_kw = {m: (1 - line.standby) * full[m] / site.chiller_kw for m in full}
    per_cycled = {m: cycling * full[m] for m in full}
    hp_on = pump.standby * site.heat_pump_full_kw
    hp_kw = (1 - pump.standby) * site.heat_pump_full_kw / site.heat_pump_kw
    for m in full:
        c[at[f"run_{m}"]] = now * per_on[m]
        c[at[f"q_{m}"]] = now * per_kw[m]
        c[at[f"cyc_{m}"]] = now * per_cycled[m]
    c[at["hp_on"]], c[at["hp"]] = now * hp_on, now * hp_kw
    c[at["hp_start"]] = site.start_cost
    c[at["electric"]] = now / site.electric_boiler
    c[at["gas"]] = site.gas_price / 1000 / site.gas_boiler
    c[at["short"]] = c[at["warm"]] = PENALTY
    c[at["under"]] = c[at["under_cold"]] = BELOW_RESERVE
    c[at["over"][0]] = OVER_LIMIT                       # one number for the whole plan
    c[at["hot"][-1]] = -heat_value
    high[at["electric"]], high[at["gas"]] = site.electric_boiler_kw, site.gas_boiler_kw
    high[at["hot"]], high[at["cold"]] = site.hot_kwh, site.cold_kwh

    rows, cols, values, least, most = [], [], [], [], []
    count = 0

    def rule(terms: list, lo, hi) -> None:
        """One row per hour; a term is (name, factor) or (name, factor, hours back)."""
        nonlocal count
        for name, factor, *back in terms:
            b = back[0] if back else 0
            rows.append(count + eye[b:])
            cols.append(np.full(n, at[name][0]) if name == "over" else at[name][:n - b])
            values.append(np.broadcast_to(factor, n)[b:])
        least.append(np.broadcast_to(np.asarray(lo, float), n))
        most.append(np.broadcast_to(np.asarray(hi, float), n))
        count += n

    first = np.zeros(n)
    first[0] = 1
    kw = site.chiller_kw
    for m in full:
        rule([(f"q_{m}", 1), (f"run_{m}", -kw)], -np.inf, 0)
        rule([(f"q_{m}", 1), (f"run_{m}", -line.lowest * kw)], 0, np.inf)
    rule([("cyc_kept", 1), ("cyc_out", 1), ("run", line.lowest * kw)], -np.inf, line.lowest * kw)
    rule([("run_kept", 1), ("run_out", 1), ("run", -1)], 0, 0)
    rule([("hp", 1), ("hp_on", -site.heat_pump_kw)], -np.inf, 0)
    rule([("hp", 1), ("hp_on", -pump.lowest * site.heat_pump_kw)], 0, np.inf)
    rule([("hp_start", 1), ("hp_on", -1), ("hp_on", 1, 1)], -float(state.running) * first, np.inf)
    # the heat pump's cold side takes no more than the chiller gives off
    rule([("hp", 1 - hp_kw), ("hp_on", -hp_on), ("q_kept", -1 - per_kw["kept"]),
          ("run_kept", -per_on["kept"]), ("cyc_kept", -1 - per_cycled["kept"])], -np.inf, 0)
    keep = 1 - site.cold_loss
    need = cooling - first * state.cold * keep
    rule([("cold", 1), ("cold", -keep, 1), ("q_kept", -1), ("q_out", -1), ("cyc_kept", -1),
          ("cyc_out", -1), ("warm", -1)], -need, -need)
    keep = 1 - site.hot_loss
    need = hot - first * state.hot * keep
    rule([("hot", 1), ("hot", -keep, 1), ("hp", -1), ("electric", -1), ("gas", -1),
          ("short", -1)], -need, -need)

    rule([("hot", 1), ("under", 1)], reserve, np.inf)
    if cold_reserve:
        rule([("cold", 1), ("under_cold", 1)], cold_reserve, np.inf)
    if np.isfinite(site.limit_kw):
        rule([(f"{kind}_{m}", factor[m]) for kind, factor in (
            ("run", per_on), ("q", per_kw), ("cyc", per_cycled)) for m in full]
             + [("hp_on", hp_on), ("hp", hp_kw), ("electric", 1 / site.electric_boiler),
                ("over", -1)], -np.inf, site.limit_kw)

    a = coo_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))),
                   (count, size)).tocsr()
    res = milp(c, integrality=whole, bounds=Bounds(low, high),
               constraints=LinearConstraint(a, np.concatenate(least), np.concatenate(most)),
               options={"mip_rel_gap": gap, "time_limit": 60.0})
    if res.x is None:
        raise RuntimeError(f"no plan found: {res.message}")
    out = {name: res.x[at[name]] for name in NAMES}
    out["cost"] = res.fun
    return out


def orders(p: dict[str, np.ndarray], hour: int, cold_floor: float = 0.0) -> Orders:
    """The planned hour as orders to the machines."""
    return Orders(p["hp"][hour] if p["hp_on"][hour] > 0.5 else 0.0, p["electric"][hour],
                  sum(p[q][hour] for q in ("q_kept", "q_out", "cyc_kept", "cyc_out")), cold_floor)
