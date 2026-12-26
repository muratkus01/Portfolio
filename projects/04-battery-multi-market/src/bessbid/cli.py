"""The studies on the validation year; each writes the tables the README quotes.

    python -m bessbid.cli ladder      forecasts, and the battery on fixed volumes (work package 1)
    python -m bessbid.cli quantiles   the price quantiles before and after calibration
    python -m bessbid.cli bids        price-dependent bids (work package 2)
    python -m bessbid.cli intraday    trading after the auction (work package 3)
    python -m bessbid.cli quarters    both again in quarter-hours, October to December
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from f2b.data import read_netztransparenz
from f2b.weather import fetch_previous_runs
from hybrid.price_forecast import LGBM_PARAMS, LGBM_ROUNDS, load_inputs

from . import bids, evaluate, features, forecast, intraday, quarters, scenarios
from .battery import Battery, plan, settle, step_hours

ROOT = Path(__file__).resolve().parents[2]
WEATHER_CACHE = ROOT / "data/raw/open_meteo"
NETZTRANSPARENZ = ROOT / "data/raw/netztransparenz"      # by hand or script, see its SOURCE.md
FIRST_TRAINING_YEAR = 2024
VALIDATION_YEAR = 2025           # the test year 2026 waits for work package 6
MONTHS = (f"{VALIDATION_YEAR}-01", f"{VALIDATION_YEAR}-12")
# The scenarios need 90 days of past forecast errors before 1 January.
BURN_IN = f"{VALIDATION_YEAR - 1}-10"
CONTROL = "no forecast: best schedules of the last days"
FIRST_DAY = pd.Timestamp(VALIDATION_YEAR, 1, 1)
WEATHER_MODELS = ("linear with weather", "LightGBM with weather")
AUCTION = {0: "fixed volumes", 4: "4 schedules", 24: "24 schedules"}
NO_AUCTION = "no auction"
AUCTION_ONLY = "no intraday trading"
HOURLY = "hourly schedules"
SLOPE = "slope of the hourly prices"
QUARTER_HOUR_AUCTION = pd.Timestamp(2025, 10, 1)
HALF_SPREADS = (0.0, 1.5, 3.0, 5.0, 10.0, 15.0)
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


def intraday_study(out: Path) -> None:
    """Trading after the auction, per auction position, intraday forecast and half-spread."""
    index = read_netztransparenz(NETZTRANSPARENZ)
    if index is None or "id_aep" not in index:
        raise SystemExit(f"no ID AEP in {NETZTRANSPARENZ}; its SOURCE.md says where to get it")
    bat, f = Battery(), load_features()
    price = f["price"]
    fc = forecast.forecast_months(f, BURN_IN, MONTHS[1], WEATHER_MODELS)[forecast.MEAN_RUNG]
    held = bids.auction_positions(fc, price, FIRST_DAY, bat, tuple(AUCTION))
    positions = {AUCTION[k]: v for k, v in held.items()}
    positions[NO_AUCTION] = {d: np.zeros(len(p)) for d, p in positions["fixed volumes"].items()}
    frame, slopes = intraday.market_frame(price, index["id_aep"],
                                          FIRST_DAY.tz_localize(features.BERLIN))
    in_year = {d: g.to_numpy(float) for d, g in price.groupby(features.delivery_day(price.index))
               if d in positions[NO_AUCTION]}

    def auction_only(name: str) -> pd.Series:
        return pd.Series({d: float(in_year[d] @ p - bat.wear_eur_mwh * np.abs(p).sum())
                          for d, p in positions[name].items()})

    def with_intraday(name: str, kind: str, spread: float) -> pd.DataFrame:
        day = intraday.trade_year(positions[name], frame, kind, slopes, bat, spread)
        paid = pd.Series({d: float(in_year[d] @ p) for d, p in positions[name].items()})
        return day.assign(net_eur=day["trading_eur"] + paid)

    daily, rows = {}, {}
    for name in positions:
        daily[(name, AUCTION_ONLY)] = only = auction_only(name)
        sold = sum(np.maximum(p, 0).sum() for p in positions[name].values())
        rows[(name, AUCTION_ONLY)] = {"net_revenue_eur": only.sum(),
                                      "cycles_per_day": sold / bat.usable_mwh / bat.eta_d
                                      / len(only), "traded_mwh": 0.0}
        for kind in intraday.FORECASTS:
            day = with_intraday(name, kind, intraday.HALF_SPREAD)
            daily[(name, kind)] = day["net_eur"]
            rows[(name, kind)] = {"net_revenue_eur": day["net_eur"].sum(),
                                  "cycles_per_day": day["discharged_mwh"].mean()
                                  / bat.usable_mwh / bat.eta_d,
                                  "traded_mwh": day["traded_mwh"].sum()}
    names = ["auction", "intraday"]
    _write(out, "intraday", pd.DataFrame(rows).T.rename_axis(names))
    d = pd.DataFrame(daily).rename_axis(columns=names)
    _write(out, "intraday_against_auction_only", pd.concat(
        {n: evaluate.paired_differences(d[n], AUCTION_ONLY) for n in positions}, names=names))
    best = "calibrated pattern"
    _write(out, "intraday_against_calibrated_pattern", pd.concat(
        {n: evaluate.paired_differences(d[n], best) for n in positions}, names=names))
    by_auction = d.xs(best, axis=1, level="intraday")
    _write(out, "intraday_by_auction", evaluate.paired_differences(by_auction, NO_AUCTION),
           "auction")
    base = daily[("24 schedules", AUCTION_ONLY)]
    spreads = {s: with_intraday("24 schedules", best, s) for s in HALF_SPREADS}
    sweep = evaluate.paired_differences(pd.DataFrame(
        {AUCTION_ONLY: base, **{s: x["net_eur"] for s, x in spreads.items()}}), AUCTION_ONLY)
    sweep["traded_mwh"] = pd.Series({s: x["traded_mwh"].sum() for s, x in spreads.items()})
    _write(out, "intraday_half_spread", sweep, "half_spread_eur_mwh")
    # Since QUARTER_HOUR_AUCTION the auction itself trades quarter-hours, which the hourly
    # schedules here do not use; the gain before and after is therefore kept apart.
    gain = (d["24 schedules"][best] - base).rename("gain_eur")
    late = np.where(gain.index < QUARTER_HOUR_AUCTION, "January to September",
                    "October to December")
    _write(out, "intraday_by_period", pd.concat(
        {k: evaluate.paired_differences(pd.DataFrame({AUCTION_ONLY: 0.0, "gain": g}),
                                        AUCTION_ONLY).assign(days=len(g))
         for k, g in gain.groupby(late)}).droplevel(1), "period")
    _write(out, "intraday_same_months", same_months(price, frame, slopes, bat), "period")
    d.round(4).to_csv(out / "intraday_daily_net_revenue_eur.csv", index_label="delivery_day")


def quarter_study(out: Path) -> None:
    """Schedules in quarter-hours, and intraday trading measured against the quarter-hourly
    auction price, on the days of the validation year whose auction trades quarter-hours."""
    import datakit

    index = read_netztransparenz(NETZTRANSPARENZ)
    if index is None or "id_aep" not in index:
        raise SystemExit(f"no ID AEP in {NETZTRANSPARENZ}; its SOURCE.md says where to get it")
    bat, f = Battery(), load_features()
    first = quarters.AUCTION_START.tz_localize(None)
    # 90 days of past errors before the first day
    hourly = forecast.forecast_months(f, f"{VALIDATION_YEAR}-07", MONTHS[1],
                                      WEATHER_MODELS)[forecast.MEAN_RUNG]
    raw = datakit.day_ahead_price(f"{VALIDATION_YEAR}-01-01",
                                  f"{VALIDATION_YEAR + 1}-01-01")["price_eur_per_mwh"]
    past = quarters.to_quarters(f["price"][f.index < raw.index[0]])
    grid = quarters.to_quarters(f["price"][f.index >= raw.index[0]]).index
    price = pd.concat([past, raw.reindex(grid, method="ffill", limit=3)])
    price = price[features.delivery_day(price.index).year <= VALIDATION_YEAR]
    until = FIRST_DAY.tz_localize(features.BERLIN)
    by_hour, _ = intraday.market_frame(f["price"], index["id_aep"], until)
    flat = quarters.to_quarters(hourly)
    shapes = {k: s.reindex(flat.index)
              for k, s in quarters.shape_forecasts(price, by_hour["usual"]).items()}
    late = price[price.index >= quarters.AUCTION_START]
    point, paths = quarters.follow_slope(hourly, f["price"], price, index["id_aep"], first)
    _write(out, "quarters_shape_accuracy", pd.DataFrame({name: {
        "mae_eur_mwh": (flat + s - price).reindex(late.index).abs().mean(),
        "shape_mae_eur_mwh": (s - shapes["realised shape"]).reindex(late.index).abs().mean(),
        "shape_correlation": s.reindex(late.index).corr(shapes["realised shape"])}
        for name, s in {**shapes, SLOPE: point - flat.reindex(point.index)}.items()}).T, "shape")

    real = {d: g.to_numpy(float) for d, g in late.groupby(features.delivery_day(late.index))}

    def revenue(position: dict) -> pd.Series:
        return pd.Series({d: step_hours(len(real[d])) * float(
            real[d] @ _as_quarters(p, real[d]) - bat.wear_eur_mwh
            * np.abs(_as_quarters(p, real[d])).sum()) for d, p in position.items()})

    sizes = (0, *bids.BLOCKS)
    held = {HOURLY: bids.auction_positions(hourly, f["price"], first, bat, sizes)}
    for name, s in shapes.items():
        held[name] = bids.auction_positions(flat + s, price.reindex(flat.index), first, bat, sizes)
    held[SLOPE] = bids.auction_positions(point, price.reindex(point.index), first, bat, sizes,
                                         scenarios=paths)
    held[CONTROL] = bids.auction_positions(flat, price, first, bat, bids.BLOCKS, control=True)
    daily = pd.DataFrame({(name, "fixed" if k == 0 else str(k)): revenue(p)
                          for name, group in held.items() for k, p in group.items()})
    daily.columns = daily.columns.set_names(["shape", "blocks"])
    best = {"hours": revenue(bids.auction_positions(f["price"][hourly.index], f["price"], first,
                                                    bat, (0,))[0]),
            "quarter-hours": revenue(bids.auction_positions(price[flat.index], price, first, bat,
                                                            (0,))[0])}
    perfect = pd.Series({k: v.sum() for k, v in best.items()})
    _write(out, "quarters_perfect_knowledge", perfect.rename("net_revenue_eur").to_frame(),
           "schedules_in")
    _write(out, "quarters_bids", pd.DataFrame({
        "net_revenue_eur": daily.sum(),
        "capture_pct": 100 * daily.sum() / perfect["quarter-hours"]}))
    sized = {k: daily.xs(k, axis=1, level="blocks") for k in ("fixed", *map(str, bids.BLOCKS))}
    names = ["blocks", "shape"]
    _write(out, "quarters_against_hours", pd.concat(
        {k: evaluate.paired_differences(d, HOURLY) for k, d in sized.items()}, names=names))
    _write(out, "quarters_against_no_forecast", pd.concat(
        {k: evaluate.paired_differences(d, CONTROL) for k, d in sized.items() if CONTROL in d},
        names=names))

    # intraday after the auction, with the pattern measured against the quarter-hourly price
    frame, slopes = intraday.market_frame(price, index["id_aep"], until, quarters.AUCTION_START)
    rows, paired = {}, {}
    for blocks in (4, 24):
        position = held[SLOPE][blocks]
        paid = pd.Series({d: step_hours(len(p)) * float(real[d] @ p)
                          for d, p in position.items()})
        days = {AUCTION_ONLY: revenue(position)}
        traded = {AUCTION_ONLY: 0.0}
        for kind in (k for k in intraday.FORECASTS if k != "raw pattern"):
            day = intraday.trade_year(position, frame, kind, slopes, bat)
            days[kind], traded[kind] = day["trading_eur"] + paid, day["traded_mwh"].sum()
        d = pd.DataFrame(days)
        rows[f"{blocks} schedules"] = pd.DataFrame({"net_revenue_eur": d.sum(),
                                                    "traded_mwh": pd.Series(traded)})
        paired[f"{blocks} schedules"] = evaluate.paired_differences(d, AUCTION_ONLY)
        daily = daily.join(d.set_axis(pd.MultiIndex.from_product(
            [[f"intraday after {blocks} schedules"], d.columns]), axis=1))
    names = ["auction", "intraday"]
    _write(out, "quarters_intraday", pd.concat(rows, names=names))
    _write(out, "quarters_intraday_against_auction_only", pd.concat(paired, names=names))
    daily.round(4).to_csv(out / "quarters_daily_net_revenue_eur.csv", index_label="delivery_day")


def _as_quarters(position: np.ndarray, real: np.ndarray) -> np.ndarray:
    return position if len(position) == len(real) else np.repeat(position, 4)


def same_months(price: pd.Series, frame: pd.DataFrame, slopes: np.ndarray,
                bat: Battery) -> pd.DataFrame:
    """October to December of both years: what the calibrated pattern adds to the control.

    Without an auction position, because the group bids need forecasts that start in 2024-10.
    The pattern is calibrated on 2024, so that year's figure is in-sample.
    """
    hours = price.groupby(features.delivery_day(price.index)).size()
    tables = {}
    for year in (VALIDATION_YEAR - 1, VALIDATION_YEAR):
        days = pd.date_range(f"{year}-10-01", f"{year}-12-31")
        empty = {d: np.zeros(hours[d]) for d in days}
        daily = pd.DataFrame({k: intraday.trade_year(empty, frame, k, slopes, bat)["trading_eur"]
                              for k in ("day-ahead price", "calibrated pattern")})
        table = evaluate.paired_differences(daily, "day-ahead price").assign(days=len(days))
        tables[f"October to December {year}"] = table.assign(
            difference_eur_per_day=table["difference_eur"] / len(days))
    return pd.concat(tables).droplevel(1)


def _write(out: Path, name: str, table: pd.DataFrame, index_label: str | None = None) -> None:
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / f"{name}.csv", index_label=index_label)
    with pd.option_context("display.width", 170, "display.max_columns", 20,
                           "display.max_rows", 60):
        print(f"\n{name}\n{table.round(3)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("study", choices=("ladder", "quantiles", "bids", "intraday", "quarters"))
    parser.add_argument("--out", type=Path, default=ROOT / f"reports/validation_{VALIDATION_YEAR}")
    args = parser.parse_args()
    {"ladder": ladder, "quantiles": quantile_study, "bids": bid_study,
     "intraday": intraday_study, "quarters": quarter_study}[args.study](args.out)


if __name__ == "__main__":
    main()
