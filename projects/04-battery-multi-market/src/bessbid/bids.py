"""Bids that depend on the price: several day schedules offered, at most one executed.

EPEX SPOT's day-ahead auction takes block orders that a battery can use. A loop is a buy and a
sell block "executed or rejected together"; in an exclusive group "a maximum of one block can
be executed"; Exclusive Links, new in 2024, combine exclusive and linked blocks (EPEX SPOT
trading brochure, December 2024). Here each candidate is one day's schedule, its purchases and
sales tied together, with a limit that asks for the wear cost, and all candidates form one
exclusive group. The auction maximises economic surplus, so it executes the candidate that
earns most at the realised prices, or none if all would lose money.

Simplifications, stated in the README: the limit on the number of blocks is a parameter, not a
quoted exchange rule; the battery does not move the price; and the algorithm's right to reject
a block that is in the money ("paradoxically rejected") is ignored.

The schedule executed is always one the battery can deliver in full, so nothing is left to
settle as imbalance.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import numpy as np
import pandas as pd

from .battery import Battery, Limits, plan, step_hours
from .features import delivery_day
from .scenarios import error_table, price_scenarios

BLOCKS = (1, 2, 4, 8, 16, 24)    # sizes of the exclusive group that are reported


def candidate_schedules(point: np.ndarray, scenarios: np.ndarray, bat: Battery,
                        limits: Limits | None = None) -> np.ndarray:
    """Distinct schedules (rows): the best one for the point forecast and for each scenario.

    Each row holds the day's charge volumes, then its discharge volumes, in MW per hour or
    quarter-hour, whichever the prices come in.
    """
    dt = step_hours(len(point))
    rows = [np.concatenate(plan(p, bat, dt=dt, limits=limits)) for p in (point, *scenarios)]
    return np.unique(np.round(rows, 6), axis=0)


def values(schedules: np.ndarray, prices: np.ndarray, bat: Battery) -> np.ndarray:
    """Net revenue in EUR of every schedule (columns) under every price path (rows)."""
    n = schedules.shape[1] // 2
    charge, discharge = schedules[:, :n], schedules[:, n:]
    wear = bat.wear_eur_mwh * (charge + discharge).sum(axis=1)
    return step_hours(n) * (np.atleast_2d(prices) @ (discharge - charge).T - wear)


def choose(value: np.ndarray, size: int, idle: bool = True) -> list[int]:
    """Greedy choice of up to `size` schedules for the group, best first.

    value: scenarios by schedules. Each step adds the schedule that most raises the mean over
    scenarios of what the auction would execute, which is the best chosen one, or nothing.
    idle: whether nothing is allowed; without it the group is bid so that one is always taken.
    """
    best, chosen = np.zeros(len(value)), []
    if not idle:
        chosen = [int(np.argmax(value.mean(axis=0)))]
        best = value[:, chosen[0]]
    for _ in range(min(size, value.shape[1]) - len(chosen)):
        gain = np.maximum(value, best[:, None]).mean(axis=0) - best.mean()
        k = int(np.argmax(gain))
        if gain[k] <= 1e-9:
            break
        chosen.append(k)
        best = np.maximum(best, value[:, k])
    return chosen


def offer(point: pd.Series, errors: pd.DataFrame, bat: Battery,
          size: int = max(BLOCKS)) -> np.ndarray:
    """The day's exclusive group: up to `size` schedules (rows), best first.

    point: the day's price forecast. errors: `error_table`'s frame; only the days before the
    delivery day are read.
    """
    return best_group(point.to_numpy(), price_scenarios(point, errors), bat, size)


def best_group(point: np.ndarray, scenarios: np.ndarray, bat: Battery, size: int,
               limits: Limits | None = None) -> np.ndarray:
    """Up to `size` schedules (rows), best first, for one forecast and its scenarios (rows)."""
    schedules = candidate_schedules(point, scenarios, bat, limits)
    idle = limits is None or limits.idle
    return schedules[choose(values(schedules, scenarios, bat), size, idle)]


def recent_plans(index: pd.DatetimeIndex, past_prices: pd.DataFrame, bat: Battery,
                 size: int = max(BLOCKS)) -> np.ndarray:
    """A control without any forecast: the best schedules of the last `size` days, latest first.

    past_prices: `error_table` of a zero forecast, i.e. realised prices by day and local slot.
    """
    zero = pd.Series(0.0, index=index)
    prices = price_scenarios(zero, past_prices, window=size)[::-1]
    dt = step_hours(len(index))
    return np.array([np.concatenate(plan(p, bat, dt=dt)) for p in prices])


def executed(schedules: np.ndarray, real: np.ndarray, bat: Battery) -> list[float]:
    """Net revenue in EUR of the first 1, 2, 4, ... schedules offered as one exclusive group."""
    if not len(schedules):
        return [0.0] * len(BLOCKS)
    paid = values(schedules, real, bat)[0]
    return [float(max(0.0, paid[:k].max())) for k in BLOCKS]


def executed_schedule(schedules: np.ndarray, real: np.ndarray, bat: Battery,
                      idle: bool = True) -> np.ndarray:
    """The schedule the auction executes, as net sale per step in MW; zeros if it takes none,
    which it may only if `idle`."""
    n = len(real)
    if not len(schedules):
        return np.zeros(n)
    paid = values(schedules, real, bat)[0]
    k = int(np.argmax(paid))
    return schedules[k, n:] - schedules[k, :n] if paid[k] > 0 or not idle else np.zeros(n)


def _one_day(point: pd.Series, real: np.ndarray, errors: pd.DataFrame, bat: Battery,
             control: bool) -> list[float]:
    group = (recent_plans(point.index, errors, bat) if control
             else offer(point, errors, bat))
    return executed(group, real, bat)


def daily_bid_value(forecast: pd.Series, price: pd.Series, first_day: pd.Timestamp, bat: Battery,
                    control: bool = False, workers: int = 10) -> pd.DataFrame:
    """Net revenue in EUR per delivery day from first_day (rows) and group size (columns).

    forecast: must reach back a full scenario window before first_day. control: ignore the
    forecast and offer the best schedules of the most recent days instead.
    """
    errors = error_table(0.0 * forecast if control else forecast, price)
    days = [(d, g) for d, g in forecast.groupby(delivery_day(forecast.index)) if d >= first_day]
    points = [g for _, g in days]
    reals = [price.reindex(g.index).to_numpy(float) for g in points]
    # each day gets only the errors before it, so a later one cannot be read by mistake
    known = [errors.loc[: d - pd.Timedelta(days=1)] for d, _ in days]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(_one_day, points, reals, known, repeat(bat), repeat(control),
                             chunksize=4))
    return pd.DataFrame(rows, index=[d for d, _ in days], columns=list(BLOCKS))


def _positions(point: pd.Series, real: np.ndarray, known: pd.DataFrame | np.ndarray,
               bat: Battery, sizes: tuple[int, ...], control: bool,
               limits: Limits | None) -> list[np.ndarray]:
    if limits is not None:
        paths = known if isinstance(known, np.ndarray) else price_scenarios(point, known)
        group = best_group(point.to_numpy(), paths, bat, max(sizes), limits)
        return [executed_schedule(group[:k], real, bat, limits.idle) for k in sizes]
    if control:
        group = recent_plans(point.index, known, bat, max(sizes))
    elif isinstance(known, np.ndarray):
        group = best_group(point.to_numpy(), known, bat, max(sizes))
    else:
        group = offer(point, known, bat, max(sizes))
    return [executed_schedule(group[:k], real, bat) for k in sizes]


def auction_positions(forecast: pd.Series, price: pd.Series, first_day: pd.Timestamp,
                      bat: Battery, sizes: tuple[int, ...], control: bool = False,
                      scenarios: dict[pd.Timestamp, np.ndarray] | None = None,
                      limits: dict[pd.Timestamp, Limits] | None = None,
                      workers: int = 10) -> dict[int, dict[pd.Timestamp, np.ndarray]]:
    """What the auction leaves the battery with: net sale in MW, by group size and day.

    One value per hour, or per quarter-hour if forecast and price are quarter-hourly.
    Size 0 stands for fixed volumes, the plan on the forecast itself, always executed.
    control: as in `daily_bid_value`; size 0 is then not allowed. scenarios: each day's price
    paths (rows); without them they are the forecast plus its past errors. limits: what each
    day's schedules must stay within, e.g. what sold reserve leaves free.
    """
    if control and 0 in sizes:
        raise ValueError("the control without a forecast has no fixed volumes")
    if control and limits is not None:
        raise ValueError("the control's past schedules do not know today's limits")
    errors = error_table(0.0 * forecast if control else forecast, price)
    days = [(d, g) for d, g in forecast.groupby(delivery_day(forecast.index)) if d >= first_day]
    points = [g for _, g in days]
    reals = [price.reindex(g.index).to_numpy(float) for g in points]
    known = [errors.loc[: d - pd.Timedelta(days=1)] if scenarios is None else scenarios[d]
             for d, _ in days]
    within = [None if limits is None else limits[d] for d, _ in days]
    groups = tuple(k for k in sizes if k)
    out: dict[int, dict[pd.Timestamp, np.ndarray]] = {k: {} for k in sizes}
    if 0 in sizes:
        for (d, g), lim in zip(days, within):
            charge, discharge = plan(g.to_numpy(float), bat, dt=step_hours(len(g)), limits=lim)
            out[0][d] = discharge - charge
    if groups:
        with ProcessPoolExecutor(workers) as pool:
            for (d, _), row in zip(days, pool.map(_positions, points, reals, known, repeat(bat),
                                                  repeat(groups), repeat(control), within,
                                                  chunksize=4)):
                for k, position in zip(groups, row):
                    out[k][d] = position
    return out
