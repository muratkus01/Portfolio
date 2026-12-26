"""Quarter-hourly prices: the shape within the hour, and a forecast of it.

Since AUCTION_START the day-ahead auction trades quarter-hours. The hourly forecast stays as it
is, trained on the hourly means; this module adds what each quarter-hour deviates from its hour.
Two sources are known at 12:00 on D-1: the auction's own prices up to D-1, published the day
before, and the pattern of the intraday index up to D-2, which exists for years before the
change. The auction's own shape is used once MIN_DAYS of it exist, the index's until then.

`follow_slope` goes one step further. Where prices rise from hour to hour they also rise within
the hour, so the shape is read from the slope of the hourly prices, and every scenario gets the
shape that belongs to its own hourly prices.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import BERLIN, delivery_day
from .scenarios import WINDOW_DAYS, error_table, local_slot, past_errors

AUCTION_START = pd.Timestamp("2025-10-01", tz=BERLIN)
SHAPE_DAYS = 28                  # as many days as the intraday pattern; not tuned
MIN_DAYS = 7                     # set before any result was seen
OFFSETS_H = np.array([-0.375, -0.125, 0.125, 0.375])     # quarter-hour's middle in its hour


def to_quarters(hourly: pd.Series) -> pd.Series:
    """Each hourly value repeated for its four quarter-hours."""
    index = (hourly.index.repeat(4)
             + pd.to_timedelta(np.tile([0, 15, 30, 45], len(hourly)), unit="min"))
    return pd.Series(np.repeat(hourly.to_numpy(float), 4), index=index)


def within_hour(x: pd.Series) -> pd.Series:
    """What each quarter-hour deviates from the mean of its hour."""
    return x - x.groupby(x.index.floor("h")).transform("mean")


def own_shape(price: pd.Series, days: int = SHAPE_DAYS, min_days: int = MIN_DAYS) -> pd.Series:
    """The auction's mean shape within the hour over the last `days` days up to D-1.

    price: quarter-hourly day-ahead price. Only days since AUCTION_START count; NaN where fewer
    than `min_days` of them are there.
    """
    shape = within_hour(price)
    shape = shape[shape.index >= AUCTION_START]
    slot = local_slot(shape.index, quarters=True)
    table = shape.groupby([delivery_day(shape.index), slot]).mean().unstack().interpolate(axis=1)
    mean = table.asfreq("D").rolling(days, min_periods=min_days).mean().shift(1)
    at = mean.index.get_indexer(delivery_day(shape.index))
    return pd.Series(mean.to_numpy()[at, slot], index=shape.index).reindex(price.index)


def shape_forecasts(price: pd.Series, index_pattern: pd.Series) -> dict[str, pd.Series]:
    """Forecasts of the shape within the hour, all 0 before AUCTION_START.

    price: quarter-hourly day-ahead price. index_pattern: `intraday.market_frame`'s `usual`,
    measured against the HOURLY price, so that it holds the index's own shape.
    The last entry is the realised shape, a reference that nobody knows at the gate.
    """
    late = price.index >= AUCTION_START
    from_index = within_hour(index_pattern.reindex(price.index))
    own = own_shape(price)
    table = {"none": 0.0 * price, "intraday index's pattern": from_index,
             "auction's own last days": own.fillna(from_index),
             "realised shape": within_hour(price)}
    return {name: s.where(late, 0.0) for name, s in table.items()}


def slope_shape(hourly: np.ndarray) -> np.ndarray:
    """The shape within the hour if prices moved in straight lines: rows of 4 values per hour.

    hourly: one day's prices per row. The slope of an hour is half the difference between its
    neighbours; the day's first and last hour use their one neighbour.
    """
    hourly = np.atleast_2d(hourly)
    slope = np.empty_like(hourly, dtype=float)
    slope[:, 1:-1] = (hourly[:, 2:] - hourly[:, :-2]) / 2
    slope[:, 0], slope[:, -1] = hourly[:, 1] - hourly[:, 0], hourly[:, -1] - hourly[:, -2]
    return np.repeat(slope, 4, axis=1) * np.tile(OFFSETS_H, hourly.shape[1])


def _factor(shape: pd.Series, lines: pd.Series) -> float:
    """Least-squares factor by which the shape exceeds the straight lines."""
    return float(lines @ shape / (lines @ lines))


def follow_slope(forecast: pd.Series, hourly: pd.Series, price: pd.Series, id_aep: pd.Series,
                 first_day: pd.Timestamp) -> tuple[pd.Series, dict[pd.Timestamp, np.ndarray]]:
    """Quarter-hourly forecast from first_day on, and WINDOW_DAYS price paths per day.

    forecast, hourly: hourly forecast and day-ahead price. price: quarter-hourly day-ahead
    price. id_aep: the intraday index.

    The shape is the straight lines through the hourly prices times a factor, plus what past
    days had beyond that. Both come from the auction's days up to D-1. Until MIN_DAYS of them
    exist, the factor comes from the index's last WINDOW_DAYS days up to D-2, and nothing is
    added. Scenario s takes the hourly error of day s and, if the auction traded quarter-hours
    that day, also its shape beyond the lines; older days borrow one from the days that did.
    """
    day = delivery_day(price.index)
    known = hourly.reindex(price.index[::4])
    lines = pd.Series(np.concatenate(
        [slope_shape(g.to_numpy())[0] for _, g in known.groupby(delivery_day(known.index))]),
        index=price.index)
    shape, index_shape = within_hour(price), within_hour(id_aep.reindex(price.index))
    index_shape = index_shape.clip(*index_shape[day < first_day].quantile([0.01, 0.99]))
    errors, started = error_table(forecast, hourly), price.index >= AUCTION_START
    points, paths = [], {}
    for d, fc in forecast.groupby(delivery_day(forecast.index)):
        if d < first_day:
            continue
        own = started & (day < d)
        slots = (np.asarray(fc.index.tz_convert(BERLIN).hour)[:, None] * 4 + np.arange(4)).ravel()
        hours = fc.to_numpy(float) + past_errors(errors, d)[:, slots[::4] // 4]
        beyond = np.zeros((WINDOW_DAYS, 96))
        mean = np.zeros(96)
        if len(day[own].unique()) >= MIN_DAYS:
            factor = _factor(shape[own], lines[own])
            left = error_table(factor * lines[own], shape[own])
            mean = left.iloc[-SHAPE_DAYS:].mean().to_numpy()
            dates = pd.date_range(d - pd.Timedelta(days=WINDOW_DAYS), periods=WINDOW_DAYS)
            at = left.index.get_indexer(dates)
            at = np.where(at >= 0, at, np.arange(WINDOW_DAYS) % len(left))
            beyond = left.to_numpy()[at]
        else:
            newest = d - pd.Timedelta(days=2)
            past = (day > newest - pd.Timedelta(days=WINDOW_DAYS)) & (day <= newest)
            factor = _factor(index_shape[past], lines[past])
        paths[d] = np.repeat(hours, 4, axis=1) + factor * slope_shape(hours) + beyond[:, slots]
        points.append(np.repeat(fc.to_numpy(float), 4)
                      + factor * slope_shape(fc.to_numpy(float))[0] + mean[slots])
    index = to_quarters(forecast[delivery_day(forecast.index) >= first_day]).index
    return pd.Series(np.concatenate(points), index=index), paths
