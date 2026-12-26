"""`python -m bessbid.cli ladder`: the forecast and battery ladder on the validation year."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
from f2b.weather import fetch_previous_runs
from hybrid.price_forecast import LGBM_PARAMS, LGBM_ROUNDS, load_inputs

from . import evaluate, features, forecast
from .battery import Battery, plan, settle

ROOT = Path(__file__).resolve().parents[2]
WEATHER_CACHE = ROOT / "data/raw/open_meteo"
FIRST_TRAINING_YEAR = 2024
VALIDATION_YEAR = 2025


def ladder(year: int, out: Path) -> None:
    """Run every rung on `year` and write the tables the README quotes."""
    if year != VALIDATION_YEAR:
        raise SystemExit(f"only the validation year {VALIDATION_YEAR} may be run; the test year "
                         "waits for work package 6 and frozen settings")
    bat = Battery()
    hourly = load_inputs(list(range(FIRST_TRAINING_YEAR, year + 1)))
    weather = fetch_previous_runs(f"{FIRST_TRAINING_YEAR}-01-01", f"{year + 1}-01-01",
                                  WEATHER_CACHE)
    f = features.build(hourly, weather)
    fc = forecast.forecast_year(f, year)
    daily = evaluate.daily_value(fc, f["price"], bat)
    q = forecast.quantiles_year(f, year)

    # What the rule "empty every midnight" costs: a year's perfect plan without it, as a bound.
    real = f["price"].reindex(fc.index).to_numpy(float)
    bound = settle(*plan(real, bat, binary=False), real, bat)

    out.mkdir(parents=True, exist_ok=True)
    evaluate.accuracy(fc, f["price"]).to_csv(out / "forecast_accuracy.csv", index_label="forecast")
    evaluate.value_table(daily, bat).to_csv(out / "battery_value.csv", index_label="forecast")
    evaluate.paired_differences(daily).to_csv(out / "paired_differences.csv",
                                              index_label="forecast")
    evaluate.quantile_table(q, f["price"]).to_csv(out / "quantiles.csv")
    monthly = daily.groupby(daily.index.month).sum()
    monthly.to_csv(out / "monthly_net_revenue_eur.csv", index_label="month")
    first = next(iter(forecast.monthly_splits(f, year)))[0]
    (out / "run.json").write_text(json.dumps({
        "year": year, "battery": asdict(bat), "lightgbm": LGBM_PARAMS, "rounds": LGBM_ROUNDS,
        "first_training_hour_utc": str(first.index[0]),
        "training_hours_first_month": len(first),
        "perfect_foresight_without_daily_reset_upper_bound_eur": bound}, indent=2) + "\n",
        encoding="utf-8")
    with pd.option_context("display.width", 160, "display.max_columns", 20):
        for name in ("forecast_accuracy", "battery_value", "paired_differences", "quantiles"):
            print(f"\n{name}\n{pd.read_csv(out / f'{name}.csv', index_col=0).round(3)}")
    print(f"\nupper bound without daily reset: {bound:,.0f} EUR")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("ladder", help="forecast and battery ladder")
    p.add_argument("--year", type=int, default=VALIDATION_YEAR)
    p.add_argument("--out", type=Path, default=ROOT / f"reports/validation_{VALIDATION_YEAR}")
    args = parser.parse_args()
    ladder(args.year, args.out)


if __name__ == "__main__":
    main()
