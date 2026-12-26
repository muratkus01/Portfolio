"""The price forecast ladder, refitted each month on earlier delivery days only.

Each month's models train on every delivery day before the month's first day. Those days'
prices were all published by 12:00 on the day before, so no forecast uses a price it could not
know. Settings are Project 02's, taken over unchanged and not tuned here.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from hybrid.price_forecast import LGBM_PARAMS, LGBM_ROUNDS

from .features import FEATURE_SETS, delivery_day

QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


@dataclass(frozen=True)
class Rung:
    """One forecast: its model, the features it reads, and whether 12:00 on D-1 knows them."""
    model: str                      # "last_week", "linear", "lightgbm" or "realised"
    features: str | None
    known_at_gate: bool


RUNGS = {
    "last week": Rung("last_week", None, True),
    "linear": Rung("linear", "market", True),
    "LightGBM": Rung("lightgbm", "market", True),
    "linear with weather": Rung("linear", "market and weather", True),
    "LightGBM with weather": Rung("lightgbm", "market and weather", True),
    # published only at 18:00 on D-1, six hours after the gate: a reference, not a candidate
    "LightGBM with TSO wind and PV": Rung("lightgbm", "market and TSO wind and PV", False),
    "realised price": Rung("realised", None, False),
}


def _design(f: pd.DataFrame, columns: list[str]) -> np.ndarray:
    """One column per hour of the day (so no intercept) and per weekday but Monday, then the
    other features as they are."""
    hours = (f["hour"].to_numpy()[:, None] == np.arange(24)).astype(float)
    days = (f["weekday"].to_numpy()[:, None] == np.arange(1, 7)).astype(float)
    rest = f[[c for c in columns if c not in ("hour", "weekday")]].to_numpy(float)
    return np.hstack([hours, days, rest])


def _fit_predict(rung: Rung, train: pd.DataFrame, target: pd.DataFrame) -> np.ndarray:
    if rung.model == "last_week":
        return target["price_d7"].to_numpy(float)
    if rung.model == "realised":
        return target["price"].to_numpy(float)
    cols = FEATURE_SETS[rung.features]
    y = train["price"].to_numpy(float)
    if rung.model == "linear":
        beta = np.linalg.lstsq(_design(train, cols), y, rcond=None)[0]
        return _design(target, cols) @ beta
    return _lightgbm(train[cols], y, target[cols], {})


def _lightgbm(x: pd.DataFrame, y: np.ndarray, x_new: pd.DataFrame, extra: dict) -> np.ndarray:
    import lightgbm

    model = lightgbm.train({**LGBM_PARAMS, **extra}, lightgbm.Dataset(x.to_numpy(float), y),
                           num_boost_round=LGBM_ROUNDS)
    return model.predict(x_new.to_numpy(float))


def monthly_splits(f: pd.DataFrame, year: int):
    """(training rows, target rows) per calendar month of `year`, by Berlin delivery day.

    Every rung trains on the same rows: those where every rung's features are complete.
    Raises ValueError if a feature is missing in a month to be forecast.
    """
    day = delivery_day(f.index)
    needed = sorted({c for cols in FEATURE_SETS.values() for c in cols}) + ["price"]
    complete = f[needed].notna().all(axis=1).to_numpy()
    for month in range(1, 13):
        first = pd.Timestamp(year, month, 1)
        inside = (day >= first) & (day < first + pd.offsets.MonthBegin(1))
        if not complete[inside].all():
            hole = f.index[inside & ~complete][0]
            raise ValueError(f"inputs missing in {first:%Y-%m}, the first at {hole}")
        yield f[(day < first) & complete], f[inside]


def forecast_year(f: pd.DataFrame, year: int) -> pd.DataFrame:
    """Every rung's price forecast for every delivery hour of `year`, EUR/MWh, by column."""
    parts = []
    for train, target in monthly_splits(f, year):
        parts.append(pd.DataFrame({name: _fit_predict(r, train, target)
                                   for name, r in RUNGS.items()}, index=target.index))
    return pd.concat(parts)


def quantiles_year(f: pd.DataFrame, year: int, features: str = "market and weather"
                   ) -> pd.DataFrame:
    """LightGBM quantiles of the price per delivery hour of `year`, columns QUANTILES.

    Each level is its own model; crossing levels are sorted.
    """
    cols, parts = FEATURE_SETS[features], []
    for train, target in monthly_splits(f, year):
        y = train["price"].to_numpy(float)
        q = np.column_stack([_lightgbm(train[cols], y, target[cols],
                                       {"objective": "quantile", "alpha": a})
                             for a in QUANTILES])
        parts.append(pd.DataFrame(np.sort(q, axis=1), index=target.index, columns=QUANTILES))
    return pd.concat(parts)
