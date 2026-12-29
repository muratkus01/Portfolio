"""Checks on measured flows, temperatures and loads.

Every check marks the minutes it objects to. What counts as unusual (how long a sensor may show
the same value, which range it moves in) is learned on reference days, never on the days checked.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .dairy import Circuit

CHECKS = ("missing", "frozen", "out of range", "negative flow", "wrong direction", "balance")


def constant_runs(x: pd.Series) -> pd.Series:
    """For each sample, how many samples in a row show the same value (missing ones: 0)."""
    v = x.to_numpy(float)
    starts = np.flatnonzero(np.concatenate([[True], v[1:] != v[:-1]]))
    lengths = np.diff(np.concatenate([starts, [len(v)]]))
    return pd.Series(np.where(np.isnan(v), 0, np.repeat(lengths, lengths)), index=x.index)


def spacing(x: pd.Series) -> float:
    """Median distance in samples between the points where the course bends.

    1 for a real measurement in every sample. If readings were taken every n samples and the
    rest was filled in with straight lines, it is n.
    """
    v = x.to_numpy(float)
    bend = np.abs(v[2:] - 2 * v[1:-1] + v[:-2]) > 1e-6 * np.maximum(1, np.abs(v[1:-1]))
    at = np.flatnonzero(bend)
    return float(np.median(np.diff(at))) if len(at) > 1 else np.nan


def heat_per_flow(frame: pd.DataFrame, c: Circuit) -> float:
    """kWh per m3 and K that the file's own loads were calculated with (median)."""
    spread = frame[c.warm] - frame[c.cold]
    usable = (frame[c.flow] > 0.1 * frame[c.flow].max()) & (spread.abs() > 0.3)
    return float((frame[c.load] / (frame[c.flow] * spread))[usable].median())


def cooling_load(frame: pd.DataFrame, c: Circuit, per_flow: float) -> pd.Series:
    """kW from flow and temperatures; negative where the sensors claim heating."""
    return per_flow * frame[c.flow] * (frame[c.warm] - frame[c.cold])


@dataclass(frozen=True)
class Limits:
    """What the reference days showed for one circuit."""
    longest_constant: dict[str, float]     # samples
    low: dict[str, float]                  # range while the pump runs
    high: dict[str, float]
    flowing: float                         # m3/h from which the temperatures mean something
    per_flow: float                        # kWh per m3 and K

    @classmethod
    def learn(cls, days: pd.DataFrame, c: Circuit) -> "Limits":
        sensors = [c.flow, c.warm, c.cold]
        # temperatures of a pipe that stands still drift to the room's and say nothing
        flowing = 0.1 * float(days[c.flow].max())
        moving = days.loc[days[c.flow] > flowing, sensors]
        margin = 0.1 * (moving.max() - moving.min())
        # a pump that stands still shows zero for as long as it likes
        runs = {s: constant_runs(days[s]).where(days[s] != 0, 0).max() for s in sensors}
        return cls({s: 2.0 * r for s, r in runs.items()},
                   (moving.min() - margin).to_dict(), (moving.max() + margin).to_dict(),
                   flowing, heat_per_flow(days, c))


def check(frame: pd.DataFrame, c: Circuit, limits: Limits) -> pd.DataFrame:
    """One column per check, True for each sample it objects to."""
    sensors = [c.flow, c.warm, c.cold]
    x = frame[sensors]
    flowing = x[c.flow].abs() > limits.flowing
    load = cooling_load(frame, c, limits.per_flow)
    frozen = pd.concat([(constant_runs(x[s]) > limits.longest_constant[s]) & (x[s] != 0)
                        for s in sensors], axis=1)
    low, high = pd.Series(limits.low), pd.Series(limits.high)
    outside = (x.lt(low) | x.gt(high)).mul(flowing, axis=0)
    return pd.DataFrame({
        "missing": frame[[*sensors, c.load]].isna().any(axis=1),
        "frozen": frozen.any(axis=1),
        "out of range": outside.any(axis=1),
        "negative flow": x[c.flow] < 0,
        "wrong direction": flowing & (x[c.warm] < x[c.cold]),
        "balance": (frame[c.load] - load).abs() > np.maximum(1.0, 0.05 * load.abs()),
    })[list(CHECKS)]


def missing_minutes(index: pd.DatetimeIndex, step: str = "1min") -> int:
    """Time stamps absent from an even grid; raises on duplicates and on disorder."""
    if not index.is_monotonic_increasing or index.has_duplicates:
        raise ValueError("time stamps are out of order or doubled")
    return len(pd.date_range(index[0], index[-1], freq=step)) - len(index)
