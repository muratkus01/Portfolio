"""aFRR capacity sold before the day-ahead auction, and what it leaves the battery free to do.

Bids for all products of day D close at 09:00 on D-1 and the awards are known at 09:30, both
before the day-ahead auction at 12:00. The order here is the same: bid prices from past
auctions, whole MW from a plan over past days' day-ahead prices, awards, and then the
day-ahead schedules within what the awards leave (`limits`). At 09:00 neither the weather
forecast used at 12:00 nor the day-ahead price of D exists, so the decision reads neither.

There are 12 products a day: six 4-hour blocks of the Berlin day, positive ("up") and negative
("down"). The auction pays as bid. Activation is not modelled: no balancing energy is called
or paid. The results come from Project 02's loader, and so does the reading of the
prequalification conditions behind `Rules`.
"""
from __future__ import annotations

from dataclasses import dataclass
from itertools import repeat

import numpy as np
import pandas as pd
from hybrid.afrr_data import load_capacity_results
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import bmat, coo_matrix, csr_matrix, diags, eye, kron, vstack

from .battery import Battery, Limits, step_hours
from .features import BERLIN, delivery_day
from .parallel import process_pool
from .scenarios import error_table, price_scenarios

DIRECTIONS = ("up", "down")
BLOCKS_PER_DAY = 6
SCENARIO_DAYS = 28               # past days the reservation is planned on; set, not tuned
START_FRAC = 0.5                 # stored energy at midnight, chosen on 2024 (cli, afrr)


@dataclass(frozen=True)
class Rules:
    """What a reservation keeps free in the battery.

    hours: energy, or room for energy, kept per reserved MW. One hour needs a storage
        management that buys or sells back what a call takes; without one it is four.
    recharge_power: keep the power for that as well. While a call for positive reserve is
        bought back at full rate, the negative reserve still has to be available, and the
        other way round, so every MW is then sold once: to one direction or to the energy
        market.
    floor_hours: the least energy per reserved direction, in hours of the battery's power.
    """
    hours: float = 1.0
    recharge_power: bool = True
    floor_hours: float = 0.25


def capacity_prices(years: list[int]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """German average and marginal capacity price in EUR/MW/h, one row per delivery day.

    The 12 columns are (direction, block), "up" first, the order used throughout.
    """
    table = pd.concat([load_capacity_results(y).table for y in years])
    table = table.assign(day=pd.to_datetime(table["date"]), block=table["start_h"] // 4)
    columns = pd.MultiIndex.from_product([DIRECTIONS, range(BLOCKS_PER_DAY)])
    wide = table.pivot(index="day", columns=["direction", "block"], values=["average", "marginal"])
    return wide["average"][columns], wide["marginal"][columns]


def previous_average(average: pd.DataFrame) -> pd.DataFrame:
    """Project 02's bid: the same product's average of the day before, to whole cents."""
    return average.shift(1).round(2)


def best_recent(marginal: pd.DataFrame, window: int) -> pd.DataFrame:
    """The bid that would have earned most over the last `window` days, per product.

    A bid b earns b on every day whose marginal price reached it. The best b is therefore one
    of the past marginal prices. The first `window` days have no bid (NaN).
    """
    m = marginal.to_numpy(float)
    out = np.full_like(m, np.nan)
    for i in range(window, len(m)):
        past = np.sort(m[i - window:i], axis=0)                    # ascending
        reached = (past[None] >= past[:, None]).sum(axis=1)        # days that accept past[k]
        out[i] = np.take_along_axis(past, (past * reached).argmax(axis=0)[None], axis=0)[0]
    return pd.DataFrame(out, marginal.index, marginal.columns)


def paid(bid: pd.DataFrame, marginal: pd.DataFrame) -> pd.DataFrame:
    """EUR/MW/h a bid is paid: itself up to the marginal price, nothing above it.

    A bid equal to the marginal price counts as accepted, as in Project 02.
    """
    return bid.where(bid <= marginal, 0.0)


def blocks(index: pd.DatetimeIndex) -> np.ndarray:
    """The 4-hour block (0 to 5) of each step, by Berlin wall-clock hour."""
    return np.asarray(index.tz_convert(BERLIN).hour) // 4


def _energy_kept(up, down, bat: Battery, rules: Rules):
    """MWh above the lower limit that `up` MW need, and MWh of room that `down` MW need."""
    floor = rules.floor_hours * bat.power_mw
    need = [np.where(np.asarray(r) > 0, np.maximum(rules.hours * np.asarray(r, float), floor), 0.0)
            for r in (up, down)]
    return need[0] / bat.eta_d, need[1] * bat.eta_c


def limits(up: np.ndarray, down: np.ndarray, block: np.ndarray, bat: Battery, rules: Rules,
           start: float) -> Limits:
    """What reservations of `up` and `down` MW (per block) leave for a day-ahead schedule.

    block: the block of each step. start: energy above the lower limit at both ends of the day.
    The level is linear within a step, so holding it at the ends holds it throughout.
    """
    up, down = np.asarray(up, float), np.asarray(down, float)
    stored, room = _energy_kept(up, down, bat, rules)
    following = np.append(block[1:], block[-1])
    other = up + down if rules.recharge_power else None
    result = Limits(
        charge_max=bat.power_mw - (down if other is None else other)[block],
        discharge_max=bat.power_mw - (up if other is None else other)[block],
        level_min=np.maximum(stored[block], stored[following]),
        level_max=bat.usable_mwh - np.maximum(room[block], room[following]), start=start)
    if (min(result.charge_max.min(), result.discharge_max.min()) < 0
            or stored[block[0]] > start + 1e-9
            or start > bat.usable_mwh - room[block[0]] + 1e-9):
        raise ValueError("the battery cannot hold these reservations")
    return result


def decide(prices: np.ndarray, bid: np.ndarray, block: np.ndarray, bat: Battery, rules: Rules,
           start: float) -> np.ndarray:
    """Whole MW to offer per product (12 values), planned as if every offer were accepted.

    prices: day-ahead price scenarios (rows) in the steps of the day. bid: EUR/MW/h per
    product; one that is missing or not above 0 is not offered. The plan maximises the capacity
    payment plus the mean over scenarios of what the best schedule still earns, each scenario
    with its own schedule, because the group bid of `bids` can still react to the price.
    An offer that is refused costs nothing: every constraint it carried falls away.
    Charging and discharging in one step is not excluded, which matters only below
    `Battery.burn_price` and only for this decision, not for a schedule that is bid.
    """
    if bat.cycles_per_day is not None:
        raise ValueError("the reserve decision does not know a limit on cycles")
    prices = np.atleast_2d(prices)
    s, n = prices.shape
    dt, p, k = step_hours(n), bat.power_mw, BLOCKS_PER_DAY
    bid = np.where(np.nan_to_num(bid) > 0, bid, 0.0)
    hours = np.bincount(block, minlength=k) * dt
    unit, none = eye(n), csr_matrix((n, n))
    at = [coo_matrix((np.ones(n), (np.arange(n), b)), (n, k))
          for b in (block, np.append(block[1:], block[-1]))]
    zero = csr_matrix((n, k))
    # first stage: MW up, MW down, up offered, down offered; per scenario: charge, discharge, level
    both = at[0] if rules.recharge_power else zero
    floor = rules.floor_hours * p
    first = [[both, at[0], zero, zero], [at[0], both, zero, zero]]
    second = [[unit, none, none], [none, unit, none]]
    upper = [np.full(2 * n, p)]
    for a in at:
        first += [[rules.hours / bat.eta_d * a, zero, zero, zero],
                  [zero, zero, floor / bat.eta_d * a, zero],
                  [zero, rules.hours * bat.eta_c * a, zero, zero],
                  [zero, zero, zero, floor * bat.eta_c * a]]
        second += [[none, none, -unit]] * 2 + [[none, none, unit]] * 2
        upper += [np.zeros(2 * n), np.full(2 * n, bat.usable_mwh)]
    coupling = bmat([[vstack([bmat(first)] * s), kron(eye(s), bmat(second))]]).tocsr()
    before = diags([1.0], [-1], shape=(n, n))
    balance = bmat([[-dt * bat.eta_c * unit, dt / bat.eta_d * unit, unit - before]])
    balance = bmat([[csr_matrix((s * n, 4 * k)), kron(eye(s), balance)]]).tocsr()
    begin = np.tile(np.r_[start, np.zeros(n - 1)], s)
    whole = eye(2 * k)
    offered = bmat([[whole, -p * whole, csr_matrix((2 * k, 3 * n * s))]]).tocsr()

    cost = np.concatenate([-np.tile(hours, 2) * bid, np.zeros(2 * k), *(
        dt / s * np.r_[q + bat.wear_eur_mwh, bat.wear_eur_mwh - q, np.zeros(n)] for q in prices)])
    top = np.where(bid > 0, p, 0.0)
    # the day starts at a given level, which bounds what its first block can hold
    can_up, can_down = start * bat.eta_d, (bat.usable_mwh - start) / bat.eta_c
    for j, can in ((0, can_up), (k, can_down)):
        top[j] = min(top[j], can / rules.hours) if can >= floor else 0.0
    level = np.full(n, bat.usable_mwh)
    level_low = np.zeros(n)
    level[-1] = level_low[-1] = start
    res = milp(cost, constraints=[LinearConstraint(coupling, -np.inf,
                                                   np.tile(np.concatenate(upper), s)),
                                  LinearConstraint(balance, begin, begin),
                                  LinearConstraint(offered, -np.inf, 0.0)],
               bounds=Bounds(np.r_[np.zeros(4 * k), np.tile(np.r_[np.zeros(2 * n), level_low], s)],
                             np.r_[top, np.ones(2 * k),
                                   np.tile(np.r_[np.full(2 * n, p), level], s)]),
               integrality=np.r_[np.ones(4 * k), np.zeros(3 * n * s)],
               options={"mip_rel_gap": 1e-3})
    if res.status != 0:
        raise RuntimeError(f"aFRR offer not solved to optimality: {res.message}")
    return np.round(res.x[:2 * k])


def without_trading(bid: np.ndarray, bat: Battery, rules: Rules, start: float) -> np.ndarray:
    """Whole MW to offer per product if the battery stays at `start` and trades no energy."""
    up, down = (g.ravel() for g in np.meshgrid(*[np.arange(int(bat.power_mw) + 1)] * 2))
    stored, room = _energy_kept(up, down, bat, rules)
    fits = (stored <= start) & (room <= bat.usable_mwh - start)
    if rules.recharge_power:
        fits &= up + down <= bat.power_mw
    up, down = up[fits], down[fits]
    bid = np.nan_to_num(bid)
    best = np.argmax(np.outer(bid[:BLOCKS_PER_DAY], up) + np.outer(bid[BLOCKS_PER_DAY:], down),
                     axis=1)
    return np.concatenate([up[best], down[best]]).astype(float)


def offers(price: pd.Series, bid: pd.DataFrame, days: pd.DatetimeIndex, bat: Battery,
           rules: Rules, start: float, workers: int = 16) -> pd.DataFrame:
    """MW offered per delivery day (rows) and product, from the SCENARIO_DAYS days before each.

    price: day-ahead prices in the steps the schedules are bid in. Only those of earlier
    delivery days are read, which the auctions up to D-2 had all set by 09:00 on D-1.
    """
    zero = 0.0 * price
    past = error_table(zero, price)
    parts = dict(list(zero.groupby(delivery_day(price.index))))
    scenarios = [price_scenarios(parts[d], past.loc[:d - pd.Timedelta(days=1)], SCENARIO_DAYS)
                 for d in days]
    steps = [blocks(parts[d].index) for d in days]
    bids = [bid.loc[d].to_numpy(float) for d in days]
    with process_pool(workers) as pool:
        rows = list(pool.map(decide, scenarios, bids, steps, repeat(bat), repeat(rules),
                             repeat(start), chunksize=4))
    return pd.DataFrame(rows, days, bid.columns)


def day_limits(index: pd.DatetimeIndex, held: pd.DataFrame, bat: Battery, rules: Rules,
               start: float) -> dict[pd.Timestamp, Limits]:
    """`limits` for every delivery day of `held` (MW per product), on the steps of `index`."""
    parts = index.to_series().groupby(delivery_day(index))
    return {d: limits(held.loc[d, "up"], held.loc[d, "down"], blocks(g.index), bat, rules, start)
            for d, g in parts if d in held.index}


def capacity_revenue(held: pd.DataFrame, price: pd.DataFrame,
                     index: pd.DatetimeIndex) -> pd.Series:
    """EUR per delivery day for `held` MW at `price` EUR/MW/h, for each block's real length."""
    day = delivery_day(index)
    counts = pd.crosstab(day, blocks(index))
    steps = counts.sum(axis=1)
    hours = counts.mul(steps.map(step_hours), axis=0).loc[held.index].to_numpy()
    return pd.Series((held.to_numpy() * price.loc[held.index].fillna(0.0).to_numpy()
                      * np.tile(hours, 2)).sum(axis=1), held.index)
