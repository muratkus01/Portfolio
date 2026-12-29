"""Price scenarios and calibrated quantiles from a forecast's own recent errors.

At 12:00 on D-1 the prices of D-1 are known, from the auction the day before. The errors of the
last WINDOW_DAYS delivery days up to D-1 are therefore known as well, and each of them, taken
as a whole day, is one scenario for D: the forecast plus that day's 24 errors. Whole days keep
the way errors of neighbouring hours move together, which decides what a battery can earn.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .features import BERLIN, delivery_day

WINDOW_DAYS = 90                 # chosen before any result was seen, not tuned


def local_slot(index: pd.DatetimeIndex, quarters: bool) -> np.ndarray:
    """The local hour (0 to 23), or with `quarters` the local quarter-hour (0 to 95)."""
    local = index.tz_convert(BERLIN)
    return np.asarray(local.hour * 4 + local.minute // 15 if quarters else local.hour)


def error_table(forecast: pd.Series, price: pd.Series) -> pd.DataFrame:
    """Realised price minus forecast, one row per delivery day and one column per local hour,
    or per local quarter-hour if the forecast is quarter-hourly.

    The hour the spring clock change skips is interpolated from its neighbours; the one the
    autumn change repeats is averaged.
    """
    err = price.reindex(forecast.index) - forecast
    quarters = bool(forecast.index.minute.any())
    table = err.groupby([delivery_day(err.index), local_slot(err.index, quarters)]).mean()
    return (table.unstack().reindex(columns=range(96 if quarters else 24))
            .interpolate(axis=1))


def past_errors(errors: pd.DataFrame, day: pd.Timestamp, window: int = WINDOW_DAYS) -> np.ndarray:
    """The errors of the `window` delivery days before `day`, one row per day.

    Raises ValueError if fewer days are there, so no day is planned on a thinner sample.
    """
    rows = errors.loc[day - pd.Timedelta(days=window): day - pd.Timedelta(days=1)]
    if len(rows) != window or rows.isna().any(axis=None):
        raise ValueError(f"{day:%Y-%m-%d} has {len(rows.dropna())} of {window} past error days")
    return rows.to_numpy()


def price_scenarios(forecast_day: pd.Series, errors: pd.DataFrame,
                    window: int = WINDOW_DAYS) -> np.ndarray:
    """Scenarios (rows) of the day's prices: its forecast plus each past day's errors."""
    day = delivery_day(forecast_day.index)[0]
    slots = local_slot(forecast_day.index, quarters=errors.shape[1] == 96)
    return forecast_day.to_numpy() + past_errors(errors, day, window)[:, slots]


def _daily(index: pd.DatetimeIndex, first_day: pd.Timestamp):
    """(day, positions of its hours, their local hours) for each delivery day from first_day."""
    days, hours = delivery_day(index), np.asarray(index.tz_convert(BERLIN).hour)
    for day in days.unique():
        if day >= first_day:
            at = np.flatnonzero(days == day)
            yield day, at, hours[at]


def error_quantiles(forecast: pd.Series, price: pd.Series, levels, first_day: pd.Timestamp,
                    window: int = WINDOW_DAYS) -> pd.DataFrame:
    """Quantiles of the price around a point forecast, from its past errors of the same hour."""
    errors, parts = error_table(forecast, price), []
    for day, at, hours in _daily(forecast.index, first_day):
        q = np.quantile(past_errors(errors, day, window), list(levels), axis=0)[:, hours].T
        parts.append(pd.DataFrame(forecast.to_numpy()[at][:, None] + q,
                                  index=forecast.index[at], columns=list(levels)))
    return pd.concat(parts)


def recalibrate(quantiles: pd.DataFrame, price: pd.Series, first_day: pd.Timestamp,
                window: int = WINDOW_DAYS) -> pd.DataFrame:
    """Shift each quantile by what would have made it right over the past window, per hour.

    The shift of level a is the a-quantile of (price - quantile) over the past days; crossing
    levels are sorted.
    """
    out = []
    for a in quantiles.columns:
        out.append(error_quantiles(quantiles[a], price, [a], first_day, window)[a])
    q = pd.concat(out, axis=1)
    return pd.DataFrame(np.sort(q.to_numpy(), axis=1), index=q.index, columns=q.columns)
