"""Intraday trading after the auction: re-plan the battery every hour, trade the difference.

The auction leaves a position per hour, already paid at the day-ahead price. Every hour until
midnight the battery re-plans the rest of the day in quarter-hours and trades what its new plan
delivers beyond that position. Only the coming hour's trades are fixed; later hours are planned
again an hour later. A trade is paid the intraday index ID AEP of its quarter-hour, less a
half-spread.

What a decision knows. The trades for the hour from h are decided LEAD_H hours before h. By
then the day-ahead prices of the day are published, and the index of every quarter-hour that
has ended is taken as known, since a trader follows the market live. The index of the
quarter-hours still to come is forecast. That is stricter than a real desk, which sees the
price of the coming hour while it trades. `SEEN` drops this one restriction; it is too generous,
because the index also holds trades made after the decision. The truth lies between the two.

The battery always ends up delivering its position, so no imbalance is left to settle.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import diags, eye, hstack

from .battery import Battery
from .features import BERLIN, delivery_day

Q = 4                            # quarter-hours per hour
DT = 1.0 / Q
LEAD_H = 1                       # decision before the delivery hour starts
PATTERN_DAYS = 28                # past days behind the quarter-hour pattern; not tuned
RECENT = 4                       # ended quarter-hours behind the last deviation; not tuned
HALF_SPREAD = 3.0                # EUR/MWh, Project 03's `id_spread_eur_mwh`
SEEN = "coming hour's index seen"
FORECASTS = ("day-ahead price", "raw pattern", "calibrated pattern", "with last deviation",
             SEEN, "realised index")


def replan(price: np.ndarray, position: np.ndarray, level: float, bat: Battery,
           half_spread: float) -> tuple[np.ndarray, np.ndarray]:
    """Charge and discharge power (MW) per quarter-hour that maximise what trading adds.

    price: forecast of the intraday index, EUR/MWh. position: power sold (+) or bought (-) in
    the auction, MW. level: energy above the lower limit at the start, MWh. The horizon ends
    empty. Raises RuntimeError if the solver does not prove optimality.
    """
    n, p = len(price), bat.power_mw
    # variables per quarter-hour: charge, discharge, level, sold, bought, charging allowed
    wear = np.full(n, bat.wear_eur_mwh)
    cost = DT * np.concatenate([wear, wear, np.zeros(n), half_spread - price, price + half_spread,
                                np.zeros(n)])
    unit, zero = eye(n), 0 * eye(n)
    before = diags([1.0], [-1], shape=(n, n))
    start = np.zeros(n)
    start[0] = level
    balance = hstack([-DT * bat.eta_c * unit, DT / bat.eta_d * unit, unit - before,
                      zero, zero, zero]).tocsr()
    delivery = hstack([-unit, unit, zero, -unit, unit, zero]).tocsr()
    constraints = [LinearConstraint(balance, start, start),
                   LinearConstraint(delivery, position, position)]
    # As in `battery.plan`, plus the spread that burning energy could save on a trade.
    binary = price.min() <= bat.burn_price + half_spread
    if binary:
        constraints += [
            LinearConstraint(hstack([unit, zero, zero, zero, zero, -p * unit]).tocsr(), -np.inf, 0),
            LinearConstraint(hstack([zero, unit, zero, zero, zero, p * unit]).tocsr(), -np.inf, p)]
    top = np.full(n, bat.usable_mwh)
    top[-1] = 0.0
    upper = np.concatenate([np.full(2 * n, p), top, np.full(2 * n, 2 * p), np.ones(n)])
    res = milp(cost, constraints=constraints, bounds=Bounds(0.0, upper),
               integrality=np.repeat([0, 0, 0, 0, 0, int(binary)], n),
               options={"mip_rel_gap": 1e-7})
    if res.status != 0:
        raise RuntimeError(f"intraday plan not solved to optimality: {res.message}")
    return res.x[:n], res.x[n:2 * n]


def pattern(deviation: pd.Series, days: int = PATTERN_DAYS) -> pd.Series:
    """The mean deviation of the same local quarter-hour over `days` past days, up to D-2.

    deviation: index minus day-ahead price. D-1 is left out because its last quarter-hours are
    still to come when the first hours of D are decided. NaN where the window is not full.
    """
    local = deviation.index.tz_convert(BERLIN)
    slot = local.hour * Q + local.minute // 15
    table = deviation.groupby([delivery_day(deviation.index), slot]).mean().unstack()
    table = table.interpolate(axis=1).asfreq("D")
    mean = table.rolling(days, min_periods=days).mean().shift(2)
    at = mean.index.get_indexer(delivery_day(deviation.index))
    return pd.Series(mean.to_numpy()[at, slot], index=deviation.index)


def _split(x: pd.Series) -> tuple[pd.Series, pd.Series]:
    """A quarter-hourly series as its hourly mean and what is left within the hour."""
    mean = x.groupby(x.index.floor("h")).transform("mean")
    return mean, x - mean


def _restarted(deviation: pd.Series, restart: pd.Timestamp | None) -> pd.Series:
    """The pattern; from `restart` on, only days since then count, and it is 0 until there are
    enough of them. Without that, days of an hourly auction would describe a quarter-hourly one."""
    usual = pattern(deviation)
    if restart is None:
        return usual
    late = deviation.index >= restart
    return usual.where(~late, pattern(deviation.where(late)).fillna(0.0))


def calibrated_pattern(deviation: pd.Series, until: pd.Timestamp,
                       restart: pd.Timestamp | None = None) -> pd.Series:
    """The pattern, clipped and scaled by what it was worth before `until`.

    A mean over 28 days that holds one price spike promises far more than follows. So the
    deviations are clipped at the larger of their 1 % and 99 % quantiles before the mean is
    taken, and the pattern's hourly mean and its shape within the hour are each multiplied by
    their least-squares slope on the quarter-hours before `until`.
    """
    past = deviation.index < until
    limit = float(np.abs(deviation[past].quantile([0.01, 0.99])).max())
    clipped = deviation.clip(-limit, limit)
    usual = _restarted(clipped, restart)
    fit = past & usual.notna().to_numpy()
    out = 0.0
    for x, y in zip(_split(usual), _split(clipped)):
        out = out + x * float(x[fit] @ y[fit] / (x[fit] @ x[fit]))
    return out


def last_deviation(surprise: pd.Series, limit: float) -> pd.Series:
    """For each delivery hour's start, the mean surprise of the last ended quarter-hours.

    surprise: deviation minus its pattern. At LEAD_H hours before the hour the newest ended
    quarter-hour starts LEAD_H * 4 + 1 steps earlier. Clipped to +/- limit.
    """
    mean = surprise.clip(-limit, limit).rolling(RECENT).mean().shift(LEAD_H * Q + 1)
    return mean[mean.index.minute == 0]


def fit_decay(surprise: pd.Series, until: pd.Timestamp) -> tuple[np.ndarray, float]:
    """How much of the last deviation is left k quarter-hours into the plan, k = 0 to 99.

    One least-squares slope per k, on quarter-hours before `until` only, with the surprise
    clipped at the 1 % and 99 % quantiles' larger magnitude, because single spikes would
    otherwise decide the slope. Returns (slopes, clip limit).
    """
    past = surprise[surprise.index < until].dropna()
    limit = float(np.abs(past.quantile([0.01, 0.99])).max())
    y = past.clip(-limit, limit)
    x = last_deviation(past, limit).dropna()
    slopes = []
    for k in range(25 * Q):
        ahead = y.reindex(x.index + pd.Timedelta(minutes=15 * k)).to_numpy()
        ok = ~np.isnan(ahead)
        slopes.append(float(x.to_numpy()[ok] @ ahead[ok] / (x.to_numpy()[ok] @ x.to_numpy()[ok])))
    return np.array(slopes), limit


def market_frame(price: pd.Series, id_aep: pd.Series, until: pd.Timestamp,
                 restart: pd.Timestamp | None = None) -> tuple[pd.DataFrame, np.ndarray]:
    """`trade_year`'s frame, and the decay slopes fitted on quarter-hours before `until`.

    price: day-ahead price per hour or quarter-hour. id_aep: the index per quarter-hour. Both
    UTC, interval starts. restart: when the auction's resolution changed, if `price` shows it.
    """
    f = pd.DataFrame({"id_aep": id_aep})
    f["price"] = price.reindex(f.index, method="ffill", limit=Q - 1)
    deviation = f["id_aep"] - f["price"]
    f["raw"] = _restarted(deviation, restart)
    f["usual"] = calibrated_pattern(deviation, until, restart)
    slopes, limit = fit_decay(deviation - f["usual"], until)
    f["recent"] = last_deviation(deviation - f["usual"], limit).reindex(f.index)
    return f, slopes


def _one_day(day_ahead: np.ndarray, raw: np.ndarray, usual: np.ndarray, recent: np.ndarray,
             real: np.ndarray, position: np.ndarray, kind: str, slopes: np.ndarray, bat: Battery,
             half_spread: float) -> tuple[float, float, float]:
    """One delivery day, hour by hour. Returns (trading result after spread and all wear in EUR,
    energy discharged in MWh, energy traded in MWh)."""
    n, level, charge, discharge = len(real), 0.0, [], []
    held = position if len(position) == n else np.repeat(position, Q)
    step = n if kind == "realised index" else Q      # a perfect plan never needs changing
    for h in range(0, n, step):
        rest = n - h
        if kind == "realised index":
            price = real[h:]
        else:
            price = day_ahead[h:].copy()
            if kind == "raw pattern":
                price += raw[h:]
            elif kind != "day-ahead price":
                price += usual[h:]
            if kind in ("with last deviation", SEEN):
                price += slopes[:rest] * recent[h // Q]
            if kind == SEEN:
                price[:Q] = real[h:h + Q]
        c, d = replan(price, held[h:], level, bat, half_spread)
        charge.append(c[:step])
        discharge.append(d[:step])
        level = float(np.clip(level + DT * (bat.eta_c * c[:step] - d[:step] / bat.eta_d).sum(),
                              0.0, bat.usable_mwh))
    c, d = np.concatenate(charge), np.concatenate(discharge)
    trade = d - c - held
    result = DT * (real @ trade - half_spread * np.abs(trade).sum()
                   - bat.wear_eur_mwh * (c + d).sum())
    return float(result), float(DT * d.sum()), float(DT * np.abs(trade).sum())


def trade_year(positions: dict[pd.Timestamp, np.ndarray], frame: pd.DataFrame, kind: str,
               slopes: np.ndarray, bat: Battery, half_spread: float = HALF_SPREAD,
               workers: int = 10) -> pd.DataFrame:
    """Every day of `positions`: trading result, energy discharged and energy traded.

    positions: per delivery day, the auction's net sale in MW per hour or quarter-hour. frame:
    quarter-hourly `price` (day-ahead), `raw` and `usual` (patterns), `recent` (last deviation,
    read on full
    hours) and `id_aep`. The result holds the wear of everything the battery does, but not the
    auction's revenue.
    """
    if kind not in FORECASTS:
        raise ValueError(f"unknown intraday forecast {kind!r}, one of {FORECASTS}")
    groups = {d: g for d, g in frame.groupby(delivery_day(frame.index)) if d in positions}
    days = list(groups)
    if len(days) < len(positions):
        raise ValueError(f"no intraday index for {len(positions) - len(days)} delivery days")
    columns = {c: [groups[d][c].to_numpy(float) for d in days] for c in frame.columns}
    recent = [r[::Q] for r in columns["recent"]]
    with ProcessPoolExecutor(workers) as pool:
        rows = list(pool.map(_one_day, columns["price"], columns["raw"], columns["usual"],
                             recent, columns["id_aep"], [positions[d] for d in days],
                             repeat(kind), repeat(slopes), repeat(bat), repeat(half_spread),
                             chunksize=4))
    return pd.DataFrame(rows, index=days, columns=["trading_eur", "discharged_mwh", "traded_mwh"])
