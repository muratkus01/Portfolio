"""Command line: `python -m heatcool.cli quality` writes the tables of the README's section 1."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from . import faults, quality
from .dairy import CIRCUITS, HOT_WATER, WEEKS, download, load

REPORTS = Path(__file__).resolve().parents[2] / "reports/data_quality"
REFERENCE_DAYS = 3                        # of each week; the other four are checked
LENGTHS = {"1 hour": 60, "6 hours": 360, "24 hours": 1440}
TRIES = 100
SAMPLING = (5, 15, 30, 60)                # minutes between two readings
WATER_KWH = 4.186 / 3600                  # per kg and K


def _write(out: Path, name: str, table: pd.DataFrame) -> None:
    table.to_csv(out / f"{name}.csv")
    print(f"\n{name}\n{table.round(3).to_string()}")


def units(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """What the loads imply about the flows' units, and how far apart the real readings are."""
    rows = {}
    for week, x in frames.items():
        for name, c in CIRCUITS.items():
            rows[(week, name)] = {"heat_per_flow": quality.heat_per_flow(x, c),
                                  "minutes_between_readings": quality.spacing(x[c.warm])}
        for name, (flow, kw) in HOT_WATER.items():
            per_kg = float((x[kw] / x[flow])[x[flow] > 0].median())
            rows[(week, name)] = {"heat_per_flow": per_kg,
                                  "implied_temperature_drop_k": per_kg / WATER_KWH,
                                  "minutes_between_readings": quality.spacing(x[flow])}
    return pd.DataFrame(rows).T.rename_axis(["week", "circuit"])


def findings(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Minutes each check objects to on the four days after the reference days."""
    rows = {}
    for week, x in frames.items():
        reference, rest = _split(x)
        for name, c in CIRCUITS.items():
            bad = quality.check(rest, c, quality.Limits.learn(reference, c))
            rows[(week, name)] = {**bad.sum(), "any": bad.any(axis=1).sum(), "minutes": len(rest)}
    return pd.DataFrame(rows).T.astype(int).rename_axis(["week", "circuit"])


def whole_week(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Facts about the raw weeks that need no reference days."""
    rows = {}
    for week, x in frames.items():
        for name, c in CIRCUITS.items():
            kw = x[c.load]
            rows[(week, name)] = {
                "missing_minutes": quality.missing_minutes(x.index) + kw.isna().sum(),
                "negative_load_minutes": (kw < 0).sum(),
                "negative_flow_minutes": (x[c.flow] < 0).sum(),
                "mean_kw": kw.mean(), "highest_kw": kw.max(),
                "energy_lost_to_negative_loads": -kw.clip(upper=0).sum() / kw.clip(lower=0).sum()}
        for name, (flow, kw) in HOT_WATER.items():
            rows[(week, name)] = {
                "missing_minutes": quality.missing_minutes(x.index) + x[kw].isna().sum(),
                "negative_load_minutes": (x[kw] < 0).sum(),
                "negative_flow_minutes": (x[flow] < 0).sum(),
                "mean_kw": x[kw].mean(), "highest_kw": x[kw].max(),
                "energy_lost_to_negative_loads":
                    -x[kw].clip(upper=0).sum() / x[kw].clip(lower=0).sum()}
    return pd.DataFrame(rows).T.rename_axis(["week", "circuit"])


def injected(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Share of injected faults found, by kind and length, over both circuits and weeks."""
    jobs = [(week, x, name) for week, x in frames.items() for name in CIRCUITS]
    with ProcessPoolExecutor(len(jobs)) as pool:
        return pd.concat(pool.map(_injected, *zip(*jobs)), ignore_index=True)


def _injected(week: str, x: pd.DataFrame, name: str) -> pd.DataFrame:
    c, (reference, rest) = CIRCUITS[name], _split(x)
    limits = quality.Limits.learn(reference, c)
    rows = [(own_meter, fault, length, week, name,
             *faults.found(rest, c, limits, fault, minutes, own_meter, TRIES))
            for own_meter in (True, False)
            for fault in faults.FAULTS for length, minutes in LENGTHS.items()]
    return pd.DataFrame(rows, columns=["load_from_own_meter", "fault", "length", "week",
                                       "circuit", "found", "median_energy_error"])


def offsets(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """How much of the cooling energy one kelvin of sensor error makes up."""
    rows = {}
    for week, x in frames.items():
        for name, c in CIRCUITS.items():
            per_k = quality.heat_per_flow(x, c) * x[c.flow].mean()
            flowing = x[c.flow] > 0.1 * x[c.flow].max()
            rows[(week, name)] = {
                "median_spread_k": (x[c.warm] - x[c.cold])[flowing].median(),
                "kw_per_k": per_k, "mean_kw": x[c.load].mean(),
                "error_per_k": per_k / x[c.load].mean()}
    return pd.DataFrame(rows).T.rename_axis(["week", "circuit"])


def sampled(x: pd.DataFrame, every: int, first: int) -> pd.DataFrame:
    """The frame as if it had been read every n minutes and filled with straight lines."""
    sparse = pd.DataFrame(np.nan, index=x.index, columns=x.columns)
    sparse.iloc[first::every] = x.iloc[first::every]
    return sparse.interpolate(limit_area="inside")


def sampling(x: pd.DataFrame) -> pd.DataFrame:
    """Error in energy and quarter-hour peak of the minute-by-minute summer week, by sampling."""
    rows = []
    for every in SAMPLING:
        for first in range(every):
            y = sampled(x, every, first)
            loads = {name: (quality.cooling_load(y, c, quality.heat_per_flow(x, c)),
                            quality.cooling_load(x, c, quality.heat_per_flow(x, c)))
                     for name, c in CIRCUITS.items()}
            loads |= {name: (y[kw], x[kw]) for name, (_, kw) in HOT_WATER.items()}
            for name, (seen, true) in loads.items():
                true = true[seen.notna()]
                seen = seen.dropna()
                peak = seen.resample("15min").mean().max() / true.resample("15min").mean().max()
                rows.append((every, name, seen.sum() / true.sum() - 1, peak - 1))
    runs = pd.DataFrame(rows, columns=["minutes_between_readings", "circuit", "energy", "peak"])
    by = runs.groupby(["circuit", "minutes_between_readings"], sort=False)
    return pd.DataFrame({f"{what}_error_{how}": getattr(by[what], how)()
                         for what in ("energy", "peak") for how in ("min", "median", "max")})


def _split(x: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    end = x.index[0].normalize() + pd.Timedelta(days=REFERENCE_DAYS)
    return x[x.index < end], x[x.index >= end]


def quality_study(out: Path) -> None:
    download()
    frames = {week: load(week) for week in WEEKS}
    _write(out, "units", units(frames))
    _write(out, "whole_week", whole_week(frames))
    _write(out, "findings", findings(frames))
    _write(out, "offsets", offsets(frames))
    _write(out, "sampling", sampling(frames["summer"]))
    runs = injected(frames)
    runs.to_csv(out / "injected_faults_runs.csv", index=False)
    _write(out, "injected_faults", runs.groupby(
        ["load_from_own_meter", "fault", "length"], sort=False)[
            ["found", "median_energy_error"]].mean())
    kw = [c.load for c in CIRCUITS.values()] + [kw for _, kw in HOT_WATER.values()]
    hourly = pd.concat({w: x[kw].resample("1h").mean() for w, x in frames.items()},
                       names=["week"]).round(3)
    hourly.to_csv(out / "loads_hourly.csv")


STUDIES = {"quality": quality_study}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=STUDIES)
    parser.add_argument("--out", type=Path, default=REPORTS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    STUDIES[args.study](args.out)


if __name__ == "__main__":
    main()
