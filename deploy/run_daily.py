"""Daily schedule run: tomorrow's battery plan for the reference household.

    python deploy/run_daily.py                      # tomorrow, only after 13:00 local time
    python deploy/run_daily.py --date 2026-03-10    # a given delivery day

Inputs
    prices  day-ahead DE-LU from Energy-Charts, through `datakit.day_ahead_price`
    load    BDEW H0 standard profile (Project 01, `prosumer.data.slp`)
    PV      Open-Meteo forecast through Project 01's PV model. For a day still ahead the
            newest model run; for today or earlier the run issued one day before.
    model   the LP window of Project 01's B3 over the delivery day, with B3's monthly
            terminal value from the committed rolling evaluation

The plan starts from an assumed state of charge (`--soc0`), because no device is connected.
It is computed once; it is not re-planned during the day.

Every run, also an aborted one, is recorded in `<out>/schedules.sqlite` and as one JSON line
in `<out>/run_daily.log`. Exit code 0: schedule written. 2: aborted on unusable input.
1: any other error.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
import tempfile
import time
import urllib.error
import uuid
from contextlib import closing
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
P01 = ROOT / "projects" / "01-prosumer-pv-bess-mpc-rl"
# This checkout wins over whatever copy of the packages is installed.
for _path in (ROOT, P01 / "src"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from datakit import day_ahead_price  # noqa: E402
from prosumer.baselines.lp_fast import solve_window_fast  # noqa: E402
from prosumer.baselines.milp import solve_window  # noqa: E402
from prosumer.data.dataset import MTU_SWITCH  # noqa: E402
from prosumer.data.pv import PVSystem, pv_power  # noqa: E402
from prosumer.data.slp import fetch_h0_table, h0_profile  # noqa: E402
from prosumer.data.weather import fetch_weather_forecast, fetch_weather_latest  # noqa: E402
from prosumer.market import tariff  # noqa: E402
from prosumer.model import site  # noqa: E402
from prosumer.scenarios import EXTENSION_RUN  # noqa: E402

LOCAL_TZ = "Europe/Berlin"
PUBLICATION_HOUR = 13
ANNUAL_KWH = 3221.0
TERMINAL_VALUES = P01 / "reports" / "rolling_eval" / "rolling_eval_terminal_values.csv"
SLP_CACHE = P01 / "data" / "raw" / "slp"
WEATHER_COLUMNS = ["ghi", "dni", "dhi", "temp_air", "wind_speed"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, started_utc TEXT NOT NULL, delivery_date TEXT NOT NULL,
    status TEXT NOT NULL, message TEXT, solver TEXT, solve_time_s REAL, input_hash TEXT,
    n_steps INTEGER, soc0_kwh REAL, terminal_value_eur_per_kwh REAL, pv_source TEXT,
    planned_net_cost_eur REAL);
CREATE TABLE IF NOT EXISTS schedule (
    run_id TEXT NOT NULL REFERENCES runs(run_id), step INTEGER NOT NULL,
    start_utc TEXT NOT NULL, start_local TEXT NOT NULL, spot_eur_per_kwh REAL,
    price_import_eur_per_kwh REAL, price_export_eur_per_kwh REAL, load_kw REAL, pv_kw REAL,
    p_bat_kw REAL, soc_kwh REAL, p_imp_kw REAL, p_exp_kw REAL,
    PRIMARY KEY (run_id, step));
"""


class ScheduleAbort(Exception):
    """The inputs do not support a schedule; the message says why."""


def delivery_steps(day: str) -> pd.DatetimeIndex:
    """Quarter-hour starts (UTC) of one local day: 96, or 92 and 100 on the clock changes."""
    start = pd.Timestamp(day).tz_localize(LOCAL_TZ)
    end = (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(LOCAL_TZ)
    return pd.date_range(start.tz_convert("UTC"), end.tz_convert("UTC"), freq="15min",
                         inclusive="left", name="timestamp")


def default_delivery_date(now: datetime) -> str:
    """Tomorrow in local time. Aborts before the day-ahead results are out."""
    local = pd.Timestamp(now).tz_convert(LOCAL_TZ)
    if local.hour < PUBLICATION_HOUR:
        raise ScheduleAbort(
            f"it is {local:%H:%M} in {LOCAL_TZ}; tomorrow's day-ahead prices are used from "
            f"{PUBLICATION_HOUR}:00. Run again later or pass --date.")
    return (local.date() + pd.Timedelta(days=1)).isoformat()


def get_prices(day: str, index: pd.DatetimeIndex) -> pd.Series:
    """Day-ahead price in EUR/kWh on the quarter-hour index. Aborts if missing or constant."""
    for attempt in range(3):
        try:
            # A fresh cache per run: a response fetched before publication must not be reused.
            with tempfile.TemporaryDirectory() as cache:
                raw = day_ahead_price(day, day, cache_dir=Path(cache))
            break
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt < 2:      # rate limit: wait and ask again
                time.sleep(60)
                continue
            if exc.code not in (400, 404):
                raise
            raise ScheduleAbort(f"day-ahead prices for {day} are missing: Energy-Charts "
                                f"answered HTTP {exc.code}") from exc
    series = raw["price_eur_per_mwh"]
    series = series[~series.index.duplicated()]

    mtu = "15min" if index[0] >= MTU_SWITCH else "1h"
    expected = index[::1 if mtu == "15min" else 4]
    values = series.reindex(expected)
    missing = int(values.isna().sum())
    if missing:
        raise ScheduleAbort(f"day-ahead prices for {day} are missing: {missing} of "
                            f"{len(expected)} market periods have no price")
    if float(values.max() - values.min()) < 1e-9:
        raise ScheduleAbort(f"day-ahead prices for {day} are constant at "
                            f"{values.iloc[0]:.2f} EUR/MWh in every market period; this is "
                            f"taken as a faulty feed")
    return values.reindex(index, method="ffill") / 1000.0


def get_load(day: str, index: pd.DatetimeIndex) -> pd.Series:
    nxt = (pd.Timestamp(day) + pd.Timedelta(days=1)).date().isoformat()
    table = fetch_h0_table(SLP_CACHE)
    return h0_profile(day, nxt, annual_kwh=ANNUAL_KWH, holidays="BY",
                      local_tz=LOCAL_TZ, table=table).reindex(index)


def get_pv(day: str, index: pd.DatetimeIndex, today: str) -> tuple[pd.Series, str]:
    """Forecast PV power in kW and the name of the forecast used."""
    # one UTC day of margin on both sides of the local delivery day
    start = (pd.Timestamp(day) - pd.Timedelta(days=1)).date().isoformat()
    end = (pd.Timestamp(day) + pd.Timedelta(days=2)).date().isoformat()
    if day > today:
        source = "open-meteo newest run"
        weather = fetch_weather_latest(start, end)
    else:
        source = "open-meteo run issued one day earlier"
        with tempfile.TemporaryDirectory() as cache:
            weather = fetch_weather_forecast(start, end, lead_days=1, cache_dir=cache)

    hours = pd.date_range(index[0].floor("1h"), index[-1].floor("1h"), freq="1h")
    needed = weather.reindex(hours)[WEATHER_COLUMNS]
    if needed.isna().any().any():
        raise ScheduleAbort(f"the PV weather forecast for {day} is incomplete: "
                            f"{int(needed.isna().any(axis=1).sum())} of {len(hours)} hours "
                            f"lack a value ({source})")
    hourly = pv_power(needed, PVSystem())
    return hourly.reindex(index, method="ffill"), source


def terminal_value(day: str) -> float:
    table = pd.read_csv(TERMINAL_VALUES, index_col=0)
    return float(table.loc[pd.Timestamp(day).month, "terminal_value_eur_per_kwh"])


def input_hash(index, spot, load, pv, soc0: float, value: float) -> str:
    """SHA-256 over everything the optimisation reads."""
    payload = {
        "start_utc": [t.isoformat() for t in index],
        "spot_eur_per_kwh": np.round(spot, 9).tolist(),
        "load_kw": np.round(load, 9).tolist(),
        "pv_kw": np.round(pv, 9).tolist(),
        "soc0_kwh": soc0, "terminal_value_eur_per_kwh": value,
        "site": asdict(EXTENSION_RUN.site), "tariff": asdict(EXTENSION_RUN.tariff),
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def compute(day: str, soc0: float, solver: str, today: str) -> tuple[dict, pd.DataFrame]:
    """Fetch the inputs for one delivery day and solve. Returns run fields and the schedule."""
    cfg, dt = EXTENSION_RUN.site, EXTENSION_RUN.dt
    if not cfg.soc_min <= soc0 <= cfg.soc_max:
        raise ScheduleAbort(f"--soc0 {soc0} kWh is outside the battery's range "
                            f"{cfg.soc_min:.3f} to {cfg.soc_max:.3f} kWh")
    index = delivery_steps(day)
    spot = get_prices(day, index).to_numpy()      # first: abort before anything else is done
    load = get_load(day, index).to_numpy()
    pv_series, pv_source = get_pv(day, index, today)
    pv = pv_series.to_numpy()
    pi = tariff.import_price(spot, index, EXTENSION_RUN.tariff)
    pe = tariff.export_price(spot, EXTENSION_RUN.tariff)
    value = terminal_value(day)

    solve = solve_window_fast if solver == "highs" else solve_window
    t0 = time.perf_counter()
    plan = solve(load, pv, pi, pe, dt, cfg, soc0, terminal_price=value)
    solve_time = time.perf_counter() - t0
    if plan is None:
        raise RuntimeError(f"{solver} found no optimal solution for {day}")

    res = site.simulate(plan["p_bat"], load, pv, dt, cfg, soc0)
    violations = {k: v for k, v in site.check_feasible(res, dt, cfg).items() if v}
    if violations:
        raise RuntimeError(f"the plan violates site limits: {violations}")
    cost = float(np.sum((res["p_imp"] * pi - res["p_exp"] * pe) * dt
                        + res["wear"] * cfg.c_deg))

    schedule = pd.DataFrame({
        "step": np.arange(len(index)),
        "start_utc": [t.isoformat() for t in index],
        "start_local": [t.isoformat() for t in index.tz_convert(LOCAL_TZ)],
        "spot_eur_per_kwh": spot, "price_import_eur_per_kwh": pi,
        "price_export_eur_per_kwh": pe, "load_kw": load, "pv_kw": pv,
        "p_bat_kw": res["p_bat"], "soc_kwh": res["soc"],
        "p_imp_kw": res["p_imp"], "p_exp_kw": res["p_exp"],
    })
    fields = {"solve_time_s": solve_time, "n_steps": len(index), "pv_source": pv_source,
              "terminal_value_eur_per_kwh": value, "planned_net_cost_eur": cost,
              "input_hash": input_hash(index, spot, load, pv, soc0, value)}
    return fields, schedule


def record(out: Path, run: dict, schedule: pd.DataFrame | None) -> None:
    """Write the run (and its schedule, if any) to SQLite and append the log line."""
    out.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(out / "schedules.sqlite")) as con, con:
        con.executescript(SCHEMA)
        con.execute(f"INSERT INTO runs ({', '.join(run)}) "
                    f"VALUES ({', '.join('?' * len(run))})", list(run.values()))
        if schedule is not None:
            schedule.assign(run_id=run["run_id"]).to_sql("schedule", con, if_exists="append",
                                                         index=False)
    with (out / "run_daily.log").open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(run) + "\n")


def main(argv: list[str] | None = None, now: datetime | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", help="delivery day YYYY-MM-DD, default tomorrow (local)")
    ap.add_argument("--soc0", type=float, default=EXTENSION_RUN.site.soc_init,
                    help="battery energy at local midnight, kWh (default: %(default).3f)")
    ap.add_argument("--solver", choices=["highs", "cbc"], default="highs",
                    help="highs: the solver of the published B3; cbc: the same LP via PuLP")
    ap.add_argument("--out", type=Path, default=ROOT / "deploy" / "out")
    args = ap.parse_args(argv)
    if args.date:
        try:
            args.date = datetime.strptime(args.date, "%Y-%m-%d").date().isoformat()
        except ValueError:
            ap.error(f"--date must be YYYY-MM-DD, got {args.date!r}")

    now = now or datetime.now(timezone.utc)
    today = pd.Timestamp(now).tz_convert(LOCAL_TZ).date().isoformat()
    run = {"run_id": uuid.uuid4().hex, "started_utc": now.isoformat(),
           "delivery_date": args.date or "unset", "status": "error", "message": None,
           "solver": args.solver, "soc0_kwh": args.soc0}
    schedule, code = None, 1
    try:
        run["delivery_date"] = args.date or default_delivery_date(now)
        fields, schedule = compute(run["delivery_date"], args.soc0, args.solver, today)
        run.update(fields, status="ok")
        code = 0
    except ScheduleAbort as exc:
        run.update(status="aborted", message=str(exc))
        code = 2
    except Exception as exc:
        run.update(message=f"{type(exc).__name__}: {exc}")

    record(args.out, run, schedule)
    print(json.dumps(run))
    if code:
        print(f"{run['status'].upper()}: no schedule written. {run['message']}",
              file=sys.stderr)
    else:
        print(f"schedule for {run['delivery_date']}: {run['n_steps']} values in "
              f"{args.out / 'schedules.sqlite'}")
    return code


if __name__ == "__main__":
    sys.exit(main())
