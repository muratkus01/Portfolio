"""The controllers, from a fixed setpoint to a plan with perfect foresight.

A controller sees, for the hour it decides on, the state of the tanks and what is known by then.
It returns orders; `plant.operate` then runs the hour with the real loads.
"""
from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from multiprocessing import get_context

import numpy as np
import pandas as pd

from . import planner
from .plant import Orders, Site, State, bill, operate
from .year import ZONE

PRICES_KNOWN_FROM = 13                  # local hour at which tomorrow's prices are out
MEAN_SPOT = 80.0                        # EUR/MWh, 2024, only to value heat left in the tank
Controller = Callable[[int, State], Orders]


@dataclass(frozen=True)
class Context:
    """The hours a controller runs through, as arrays."""
    site: Site
    spot: np.ndarray
    cooling: np.ndarray
    hot: np.ndarray
    outdoor: np.ndarray
    cooling_forecast: np.ndarray
    hot_forecast: np.ndarray
    hour: np.ndarray                    # local
    day: np.ndarray                     # number of the local day
    summer: np.ndarray                  # local summer half-year

    @classmethod
    def of(cls, site: Site, x: pd.DataFrame) -> Context:
        local = x.index.tz_convert(ZONE)
        return cls(site, *(x[c].to_numpy() for c in (
            "spot", "cooling", "hot", "outdoor", "cooling_forecast", "hot_forecast")),
            local.hour.to_numpy(), pd.factorize(local.date)[0],
            ((local.month >= 4) & (local.month <= 9)))

    @property
    def heat_value(self) -> float:
        """EUR per kWh of heat in the tank: what the heat pump needs to make it."""
        s = self.site
        return (MEAN_SPOT + s.surcharge) / 1000 * s.heat_pump_full_kw / s.heat_pump_kw


def gas_only(ctx: Context) -> Controller:
    """No heat pump: the gas boiler makes the hot water when it is drawn."""
    return lambda t, state: Orders()


def _keep(state: State, site: Site, low: float, high: float) -> bool:
    """Two-point control: on below `low`, off above `high`, else as before."""
    level = state.hot / site.hot_kwh
    return level < low or (state.running and level < high)


def setpoint(ctx: Context, low: float, high: float) -> Controller:
    """The heat pump keeps the tank between two fixed levels."""
    s = ctx.site
    return lambda t, state: Orders(s.heat_pump_kw if _keep(state, s, low, high) else 0.0)


def window(ctx: Context, starts: tuple[int, int], hours: int, floor: float) -> Controller:
    """Fills the tank in a fixed window of the day, one for winter and one for summer."""
    s = ctx.site

    def decide(t: int, state: State) -> Orders:
        start = starts[int(ctx.summer[t])]
        inside = (ctx.hour[t] - start) % 24 < hours
        on = _keep(state, s, floor, 1.0 if inside else floor + 0.15) or inside
        return Orders(s.heat_pump_kw if on else 0.0)
    return decide


def cheap_hours(ctx: Context, hours: int, floor: float) -> Controller:
    """Fills the tank in the cheapest hours of each day.

    The electric boiler joins only when using electricity earns money: otherwise the heat pump
    makes the same heat from a fifth of it.
    """
    s = ctx.site
    cheap = np.zeros(len(ctx.spot), bool)
    for d in np.unique(ctx.day):
        at = np.flatnonzero(ctx.day == d)
        cheap[at[np.argsort(ctx.spot[at], kind="stable")[:hours]]] = True

    def decide(t: int, state: State) -> Orders:
        on = cheap[t] or _keep(state, s, floor, floor + 0.15)
        electric = s.electric_boiler_kw if ctx.spot[t] + s.surcharge < 0 else 0.0
        return Orders(s.heat_pump_kw if on else 0.0, electric)
    return decide


def known_prices(ctx: Context, t: int, end: int) -> np.ndarray:
    """Prices as known in hour t; later days repeat the last known one."""
    last = ctx.day[t] + (ctx.hour[t] >= PRICES_KNOWN_FROM)
    out = ctx.spot[t:end].copy()
    for i in range(len(out)):
        if ctx.day[t + i] > last:
            out[i] = out[i - 24] if i >= 24 else ctx.spot[t + i - 24]
    return out


def rolling(ctx: Context, horizon: int = 24, exact: int = 6, loads_known: bool = False,
            reserve: float = 0.0, cold_reserve: float = 0.0,
            gap: float = 5e-3) -> Controller:
    """Plans anew every hour on known prices and expected loads, and does the first hour.

    `reserve` and `cold_reserve` are the shares of the tanks it keeps against a wrong forecast.
    The chiller itself also holds the cold one, whatever the plan expected.
    """
    cooling = ctx.cooling if loads_known else ctx.cooling_forecast
    hot = ctx.hot if loads_known else ctx.hot_forecast

    def decide(t: int, state: State) -> Orders:
        end = min(t + horizon, len(ctx.spot))
        p = planner.plan(ctx.site, state, known_prices(ctx, t, end) + ctx.site.surcharge,
                         cooling[t:end], hot[t:end], ctx.outdoor[t:end], ctx.heat_value, gap,
                         exact, reserve * ctx.site.hot_kwh,
                         cold_reserve * ctx.site.cold_kwh)
        return planner.orders(p, 0, cold_reserve * ctx.site.cold_kwh)
    return decide


def foresight(ctx: Context, horizon: int = 72, keep: int = 24, exact: int = 36,
              gap: float = 2e-3) -> Controller:
    """Knows all prices and loads of the next `horizon` hours and plans once every `keep`."""
    current: dict = {}

    def decide(t: int, state: State) -> Orders:
        if t % keep == 0:
            end = min(t + horizon, len(ctx.spot))
            current["plan"] = planner.plan(
                ctx.site, state, ctx.spot[t:end] + ctx.site.surcharge, ctx.cooling[t:end],
                ctx.hot[t:end], ctx.outdoor[t:end], ctx.heat_value, gap, exact)
        return planner.orders(current["plan"], t % keep)
    return decide


CONTROLLERS = {"gas_only": gas_only, "setpoint": setpoint, "window": window,
               "cheap_hours": cheap_hours, "rolling": rolling, "foresight": foresight}


def run(site: Site, x: pd.DataFrame, name: str, settings: dict) -> pd.DataFrame:
    """Log and bill per hour. Tanks start half full; what they hold at the end is credited."""
    ctx = Context.of(site, x)
    decide = CONTROLLERS[name](ctx, **settings)
    full = np.array(site.chiller_full_kw(ctx.outdoor))
    state = State(site.hot_kwh / 2, site.cold_kwh / 2)
    log = []
    for t in range(len(x)):
        state, row = operate(site, state, decide(t, state), ctx.cooling[t], ctx.hot[t],
                             (full[0, t], full[1, t]))
        log.append(row)
    log = pd.DataFrame(log, x.index)
    out = log.join(bill(site, log, x))
    out["tank_eur"] = 0.0
    out.iloc[-1, out.columns.get_loc("tank_eur")] = (site.hot_kwh / 2
                                                     - state.hot) * ctx.heat_value
    out["cost_eur"] = out[["electricity_eur", "gas_eur", "starts_eur", "tank_eur"]].sum(axis=1)
    return out


def _month(job: tuple) -> pd.DataFrame:
    return run(*job)


def run_years(jobs: dict[str, tuple[Site, pd.DataFrame, str, dict]],
              workers: int = 10) -> dict[str, pd.DataFrame]:
    """Every job over its whole year, month by month in parallel."""
    parts = []
    for key, (site, x, name, settings) in jobs.items():
        for _, month in x.groupby(x.index.tz_convert(ZONE).month):
            parts.append((key, (site, month, name, settings)))
    # spawned: HiGHS keeps threads after a solve, and a forked worker would wait for them
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        done = list(pool.map(_month, [job for _, job in parts]))
    return {key: pd.concat([d for (k, _), d in zip(parts, done) if k == key]) for key in jobs}
