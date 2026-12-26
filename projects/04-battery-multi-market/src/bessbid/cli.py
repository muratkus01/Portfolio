"""The studies on the validation year; each writes the tables the README quotes.

    python -m bessbid.cli ladder      forecasts, and the battery on fixed volumes (work package 1)
    python -m bessbid.cli quantiles   the price quantiles before and after calibration
    python -m bessbid.cli bids        price-dependent bids (work package 2)
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from f2b.weather import fetch_previous_runs
from hybrid.price_forecast import LGBM_PARAMS, LGBM_ROUNDS, load_inputs

from . import bids, evaluate, features, forecast, scenarios
from .battery import Battery, plan, settle

ROOT = Path(__file__).resolve().parents[2]
WEATHER_CACHE = ROOT / "data/raw/open_meteo"
FIRST_TRAINING_YEAR = 2024
VALIDATION_YEAR = 2025           # the test year 2026 waits for work package 6
MONTHS = (f"{VALIDATION_YEAR}-01", f"{VALIDATION_YEAR}-12")
# The scenarios need 90 days of past forecast errors before 1 January.
BURN_IN = f"{VALIDATION_YEAR - 1}-10"
CONTROL = "no forecast: best schedules of the last days"
FIRST_DAY = pd.Timestamp(VALIDATION_YEAR, 1, 1)
WEATHER_MODELS = ("linear with weather", "LightGBM with weather")
BID_FORECASTS = ("last week", "linear", "linear with weather", forecast.MEAN_RUNG)


def load_features() -> pd.DataFrame:
    """Features and realised prices from the first training year to the validation year's end."""
    hourly = load_inputs(list(range(FIRST_TRAINING_YEAR, VALIDATION_YEAR + 1)))
    weather = fetch_previous_runs(f"{FIRST_TRAINING_YEAR}-01-01", f"{VALIDATION_YEAR + 1}-01-01",
                                  WEATHER_CACHE)
    return features.build(hourly, weather)


def ladder(out: Path) -> None:
    """Every forecast, scored and planned on with fixed volumes."""
    bat, f = Battery(), load_features()
    fc = forecast.forecast_months(f, *MONTHS)
    daily = evaluate.daily_value(fc, f["price"], bat)

    # What the rule "empty every midnight" costs: a year's perfect plan without it, as a bound.
    real = f["price"].reindex(fc.index).to_numpy(float)
    bound = settle(*plan(real, bat, binary=False), real, bat)

    _write(out, "forecast_accuracy", evaluate.accuracy(fc, f["price"]), "forecast")
    _write(out, "battery_value", evaluate.value_table(daily, bat), "forecast")
    _write(out, "paired_differences", evaluate.paired_differences(daily), "forecast")
    daily.groupby(daily.index.month).sum().to_csv(out / "monthly_net_revenue_eur.csv",
                                                  index_label="month")
    first = next(iter(forecast.monthly_splits(f, *MONTHS)))[0]
    (out / "run.json").write_text(json.dumps({
        "year": VALIDATION_YEAR, "battery": asdict(bat), "lightgbm": LGBM_PARAMS,
        "rounds": LGBM_ROUNDS, "first_training_hour_utc": str(first.index[0]),
        "training_hours_first_month": len(first),
        "perfect_foresight_without_daily_reset_upper_bound_eur": bound}, indent=2) + "\n",
        encoding="utf-8")
    print(f"\nupper bound without daily reset: {bound:,.0f} EUR")


def quantile_study(out: Path) -> None:
    """Pinball loss and coverage of four ways to state the forecast's uncertainty."""
    f = load_features()
    price = f["price"]
    fc = forecast.forecast_months(f, BURN_IN, MONTHS[1], WEATHER_MODELS)
    raw = forecast.quantile_months(f, BURN_IN, MONTHS[1])
    in_year = features.delivery_day(raw.index) >= FIRST_DAY
    tables = {
        "LightGBM quantiles, raw": raw[in_year],
        "LightGBM quantiles, recalibrated": scenarios.recalibrate(raw, price, FIRST_DAY),
        "past errors of the linear model with weather": scenarios.error_quantiles(
            fc["linear with weather"], price, forecast.QUANTILES, FIRST_DAY),
        "past errors of the mean of both": scenarios.error_quantiles(
            fc[forecast.MEAN_RUNG], price, forecast.QUANTILES, FIRST_DAY)}
    _write(out, "quantiles", pd.concat({k: evaluate.quantile_table(q, price)
                                        for k, q in tables.items()}, names=["method"]))


def bid_study(out: Path) -> None:
    """Exclusive groups of 1 to 24 schedules against fixed volumes, per forecast."""
    bat, f = Battery(), load_features()
    price = f["price"]
    fc = forecast.forecast_months(f, BURN_IN, MONTHS[1],
                                  ("last week", "linear", *WEATHER_MODELS, "realised price"))
    fixed = evaluate.daily_value(
        fc[features.delivery_day(fc.index) >= FIRST_DAY][[*BID_FORECASTS, "realised price"]],
        price, bat)
    daily = {name: bids.daily_bid_value(fc[name], price, FIRST_DAY, bat).assign(
        fixed=fixed[name]) for name in BID_FORECASTS}
    daily[CONTROL] = bids.daily_bid_value(fc["last week"], price, FIRST_DAY, bat, control=True)
    best = fixed["realised price"].sum()
    _write(out, "bids", pd.concat({name: pd.DataFrame({
        "net_revenue_eur": d.sum(), "capture_pct": 100 * d.sum() / best,
        "days_without_trade": (d == 0).sum(), "days_with_loss": (d < 0).sum()})
        for name, d in daily.items()}, names=["forecast", "blocks"]))
    _write(out, "bids_against_fixed_volumes", pd.concat(
        {name: evaluate.paired_differences(d, "fixed") for name, d in daily.items()
         if name != CONTROL},
        names=["forecast", "blocks"]))
    # what the forecast is still worth once the bids react to the price
    by_forecast = {k: pd.DataFrame({name: d[k] for name, d in daily.items() if k in d})
                   for k in ("fixed", *bids.BLOCKS)}
    _write(out, "bids_by_forecast", pd.concat(
        {k: evaluate.paired_differences(d) for k, d in by_forecast.items()},
        names=["blocks", "forecast"]))
    # and what it is worth against offering schedules without any forecast
    _write(out, "bids_against_no_forecast", pd.concat(
        {k: evaluate.paired_differences(by_forecast[k], CONTROL) for k in bids.BLOCKS},
        names=["blocks", "forecast"]))
    # every table above follows from this one
    pd.concat(daily, axis=1, names=["forecast", "blocks"]).round(4).to_csv(
        out / "bids_daily_net_revenue_eur.csv", index_label="delivery_day")


def _write(out: Path, name: str, table: pd.DataFrame, index_label: str | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"{name}.csv", index_label=index_label)
    with pd.option_context("display.width", 170, "display.max_columns", 20,
                           "display.max_rows", 60):
        print(f"\n{name}\n{table.round(3)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", choices=("ladder", "quantiles", "bids"))
    parser.add_argument("--out", type=Path, default=ROOT / f"reports/validation_{VALIDATION_YEAR}")
    args = parser.parse_args()
    {"ladder": ladder, "quantiles": quantile_study, "bids": bid_study}[args.study](args.out)


if __name__ == "__main__":
    main()
