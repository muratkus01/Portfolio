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

from .battery import Battery, plan
from .features import delivery_day
from .scenarios import error_table, price_scenarios

BLOCKS = (1, 2, 4, 8, 16, 24)    # sizes of the exclusive group that are reported


def candidate_schedules(point: np.ndarray, scenarios: np.ndarray, bat: Battery) -> np.ndarray:
    """Distinct schedules (rows): the best one for the point forecast and for each scenario.

    Each row holds the day's charge volumes, then its discharge volumes, in MW.
    """
    rows = [np.concatenate(plan(p, bat)) for p in (point, *scenarios)]
    return np.unique(np.round(rows, 6), axis=0)


def values(schedules: np.ndarray, prices: np.ndarray, bat: Battery) -> np.ndarray:
    """Net revenue in EUR of every schedule (columns) under every price path (rows)."""
    n = schedules.shape[1] // 2
    charge, discharge = schedules[:, :n], schedules[:, n:]
    wear = bat.wear_eur_mwh * (charge + discharge).sum(axis=1)
    return np.atleast_2d(prices) @ (discharge - charge).T - wear


def choose(value: np.ndarray, size: int) -> list[int]:
    """Greedy choice of up to `size` schedules for the group, best first.

    value: scenarios by schedules. Each step adds the schedule that most raises the mean over
    scenarios of what the auction would execute, which is the best chosen one, or nothing.
    """
    best, chosen = np.zeros(len(value)), []
    for _ in range(min(size, value.shape[1])):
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
    scenarios = price_scenarios(point, errors)
    schedules = candidate_schedules(point.to_numpy(), scenarios, bat)
    return schedules[choose(values(schedules, scenarios, bat), size)]


def recent_plans(index: pd.DatetimeIndex, past_prices: pd.DataFrame, bat: Battery,
                 size: int = max(BLOCKS)) -> np.ndarray:
    """A control without any forecast: the best schedules of the last `size` days, latest first.

    past_prices: `error_table` of a zero forecast, i.e. realised prices by day and local hour.
    """
    zero = pd.Series(0.0, index=index)
    prices = price_scenarios(zero, past_prices, window=size)[::-1]
    return np.array([np.concatenate(plan(p, bat)) for p in prices])


def executed(schedules: np.ndarray, real: np.ndarray, bat: Battery) -> list[float]:
    """Net revenue in EUR of the first 1, 2, 4, ... schedules offered as one exclusive group."""
    if not len(schedules):
        return [0.0] * len(BLOCKS)
    paid = values(schedules, real, bat)[0]
    return [float(max(0.0, paid[:k].max())) for k in BLOCKS]


def executed_schedule(schedules: np.ndarray, real: np.ndarray, bat: Battery) -> np.ndarray:
    """The schedule the auction executes, as net sale per hour in MW; zeros if it takes none."""
    n = len(real)
    if not len(schedules):
        return np.zeros(n)
    paid = values(schedules, real, bat)[0]
    k = int(np.argmax(paid))
    return schedules[k, n:] - schedules[k, :n] if paid[k] > 0 else np.zeros(n)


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


def _positions(point: pd.Series, real: np.ndarray, errors: pd.DataFrame, bat: Battery,
               sizes: tuple[int, ...]) -> list[np.ndarray]:
    group = offer(point, errors, bat, max(sizes))
    return [executed_schedule(group[:k], real, bat) for k in sizes]


def auction_positions(forecast: pd.Series, price: pd.Series, first_day: pd.Timestamp,
                      bat: Battery, sizes: tuple[int, ...],
                      workers: int = 10) -> dict[int, dict[pd.Timestamp, np.ndarray]]:
    """What the auction leaves the battery with: net sale per hour in MW, by group size and day.

    Size 0 stands for fixed volumes, the plan on the forecast itself, always executed.
    """
    errors = error_table(forecast, price)
    days = [(d, g) for d, g in forecast.groupby(delivery_day(forecast.index)) if d >= first_day]
    points = [g for _, g in days]
    reals = [price.reindex(g.index).to_numpy(float) for g in points]
    known = [errors.loc[: d - pd.Timedelta(days=1)] for d, _ in days]
    groups = tuple(k for k in sizes if k)
    out: dict[int, dict[pd.Timestamp, np.ndarray]] = {k: {} for k in sizes}
    if 0 in sizes:
        for d, g in days:
            charge, discharge = plan(g.to_numpy(float), bat)
            out[0][d] = discharge - charge
    if groups:
        with ProcessPoolExecutor(workers) as pool:
            for (d, _), row in zip(days, pool.map(_positions, points, reals, known, repeat(bat),
                                                  repeat(groups), chunksize=4)):
                for k, position in zip(groups, row):
                    out[k][d] = position
    return out
