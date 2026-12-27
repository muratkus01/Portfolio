"""Sensor faults put into measured data on purpose, to see which ones the checks find."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .dairy import Circuit
from .quality import Limits, check, cooling_load

UNIT = 3.6                       # m3/h read as l/s, or the other way round
OFFSET_K = 1.0


def _gap(x: pd.DataFrame, c: Circuit) -> None:
    x[c.warm] = np.nan


def _frozen_temperature(x: pd.DataFrame, c: Circuit) -> None:
    x[c.warm] = x[c.warm].iloc[0]


def _frozen_flow(x: pd.DataFrame, c: Circuit) -> None:
    x[c.flow] = x[c.flow].iloc[0]


def _swapped(x: pd.DataFrame, c: Circuit) -> None:
    x[[c.warm, c.cold]] = x[[c.cold, c.warm]].to_numpy()


def _offset(x: pd.DataFrame, c: Circuit) -> None:
    x[c.warm] += OFFSET_K


def _unit(x: pd.DataFrame, c: Circuit) -> None:
    x[c.flow] /= UNIT


FAULTS = {
    "values lost": _gap,
    "temperature frozen": _frozen_temperature,
    "flow frozen": _frozen_flow,
    "temperature sensors swapped": _swapped,
    "temperature 1 K too high": _offset,
    "flow in the wrong unit": _unit,
}


def inject(frame: pd.DataFrame, c: Circuit, fault: str, start: int, length: int,
           per_flow: float, own_meter: bool) -> pd.DataFrame:
    """A copy of the frame with one fault from sample `start` on, for `length` samples.

    With `own_meter` the load comes from a separate heat meter and stays right. Without, it is
    calculated from the faulty sensors, as in the dairy's files.
    """
    out = frame.copy()
    part = out.iloc[start:start + length].copy()
    FAULTS[fault](part, c)
    if not own_meter:
        part[c.load] = cooling_load(part, c, per_flow)
    out.iloc[start:start + length] = part
    return out


def found(frame: pd.DataFrame, c: Circuit, limits: Limits, fault: str, length: int,
          own_meter: bool, tries: int, seed: int = 0) -> tuple[float, float]:
    """Share of faults found, and the median part of the load's energy they falsify.

    The fault starts at a random minute. It counts as found if a check objects to at least one
    of its minutes that it did not object to before.
    """
    rng = np.random.default_rng(seed)
    before = check(frame, c, limits)
    hits, wrong = 0, []
    for start in rng.integers(0, len(frame) - length + 1, tries):
        bad = inject(frame, c, fault, int(start), length, limits.per_flow, own_meter)
        new = check(bad, c, limits) & ~before
        hits += bool(new.iloc[start:start + length].to_numpy().any())
        window = slice(start, start + length)
        true = frame[c.load].iloc[window].sum()
        if true > 0:
            seen = cooling_load(bad, c, limits.per_flow).iloc[window]
            wrong.append(abs(seen.sum() / true - 1) if seen.notna().any() else np.nan)
    return hits / tries, float(np.nanmedian(wrong)) if np.isfinite(wrong).any() else np.nan
