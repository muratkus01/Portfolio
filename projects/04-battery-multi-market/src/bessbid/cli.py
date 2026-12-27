"""The studies on the validation year; each writes the tables the README quotes.

    python -m bessbid.cli ladder      forecasts, and the battery on fixed volumes (work package 1)
    python -m bessbid.cli quantiles   the price quantiles before and after calibration
    python -m bessbid.cli bids        price-dependent bids (work package 2)
    python -m bessbid.cli intraday    trading after the auction (work package 3)
    python -m bessbid.cli quarters    both again in quarter-hours, October to December
    python -m bessbid.cli afrr        aFRR capacity before the day-ahead auction (work package 4)
    python -m bessbid.cli wear        wear cost and cycles per day, for auction and intraday
    python -m bessbid.cli solvers     solve time of the plan by horizon and solver
    python -m bessbid.cli scenarios   intraday plans on many paths against plans on their mean
"""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import pandas as pd
from f2b.data import read_netztransparenz
from f2b.weather import fetch_previous_runs
from hybrid.price_forecast import LGBM_PARAMS, LGBM_ROUNDS, load_inputs

from . import (bids, evaluate, features, forecast, intraday, quarters, reserve, scenarios,
               solvers)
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
DAY_AHEAD_ONLY = "day-ahead only"
WITH_RESERVE = "aFRR and day-ahead"
RESERVE_ONLY = "aFRR only, no energy traded"
PERFECT = "all prices known"
RESERVE_RULES = {
    WITH_RESERVE: reserve.Rules(),
    "no power kept for recharging": reserve.Rules(recharge_power=False),
    "four hours of energy, no recharging": reserve.Rules(hours=4.0, recharge_power=False)}
PLANNED_ON_PATHS = ("calibrated pattern", intraday.SEEN)
ON_THE_MEAN = 0.0                # share of the surprises in a plan that knows only the mean
SHARES = (ON_THE_MEAN, 0.25, 0.5, 1.0)
CHOOSING, CHECKING, LATEST = "April to December 2024", "2025", "October to December 2025"
WEAR = (0.0, 1.5, 3.0, 6.0, 10.0, 15.0, 20.0, 30.0)      # EUR per MWh charged and discharged
CYCLES = (0.5, 1.0, 1.5, 2.0)    # most full cycles per delivery day, at the default wear cost
ANY = "any"
AUCTION_MARKET, BOTH_MARKETS = "day-ahead", "day-ahead and intraday"
HORIZON_DAYS = (1, 2, 4, 7)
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


def quarter_prices(hourly: pd.Series) -> pd.Series:
    """The auction's prices per quarter-hour to the validation year's end; until it traded
    quarter-hours, each hour's price four times."""
    import datakit

    raw = datakit.day_ahead_price(f"{VALIDATION_YEAR}-01-01",
                                  f"{VALIDATION_YEAR + 1}-01-01")["price_eur_per_mwh"]
    past = quarters.to_quarters(hourly[hourly.index < raw.index[0]])
    grid = quarters.to_quarters(hourly[hourly.index >= raw.index[0]]).index
    price = pd.concat([past, raw.reindex(grid, method="ffill", limit=3)])
    return price[features.delivery_day(price.index).year <= VALIDATION_YEAR]


def quarter_study(out: Path) -> None:
    """Schedules in quarter-hours, and intraday trading measured against the quarter-hourly
    auction price, on the days of the validation year whose auction trades quarter-hours."""
    index = read_netztransparenz(NETZTRANSPARENZ)
    if index is None or "id_aep" not in index:
        raise SystemExit(f"no ID AEP in {NETZTRANSPARENZ}; its SOURCE.md says where to get it")
    bat, f = Battery(), load_features()
    first = quarters.AUCTION_START.tz_localize(None)
    # 90 days of past errors before the first day
    hourly = forecast.forecast_months(f, f"{VALIDATION_YEAR}-07", MONTHS[1],
                                      WEATHER_MODELS)[forecast.MEAN_RUNG]
    price = quarter_prices(f["price"])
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


def reserve_study(out: Path) -> None:
    """aFRR capacity next to the day-ahead auction, against the day-ahead auction alone.

    Schedules are hourly until the auction trades quarter-hours and quarter-hourly from then.
    """
    index = read_netztransparenz(NETZTRANSPARENZ)
    if index is None or "id_aep" not in index:
        raise SystemExit(f"no ID AEP in {NETZTRANSPARENZ}; its SOURCE.md says where to get it")
    bat, f = Battery(), load_features()
    average, marginal = reserve.capacity_prices([VALIDATION_YEAR - 1, VALIDATION_YEAR])
    bid = reserve.previous_average(average)
    _write(out, "afrr_bid_rules", _bid_rules(average, marginal))
    _write(out, "afrr_settings_2024", _midnight_levels(f["price"], bid, marginal, bat), "midnight")

    fc = forecast.forecast_months(f, BURN_IN, MONTHS[1], WEATHER_MODELS)[forecast.MEAN_RUNG]
    price, first = quarter_prices(f["price"]), quarters.AUCTION_START.tz_localize(None)
    point, paths = quarters.follow_slope(fc, f["price"], price, index["id_aep"], first)
    # one part per resolution: price, forecast, scenarios, first day
    late = price.index >= quarters.AUCTION_START
    parts = [(f["price"][f.index < quarters.AUCTION_START],
              fc[fc.index < quarters.AUCTION_START], None, FIRST_DAY),
             (price, point, paths, first)]
    steps = parts[0][0].index.append(price.index[late])
    traded = pd.concat([parts[0][0], price[late]])
    real = {d: g.to_numpy(float) for d, g in traded.groupby(features.delivery_day(traded.index))
            if d >= FIRST_DAY}
    days = pd.DatetimeIndex(real)
    awarded = reserve.paid(bid, marginal).loc[days]
    start = reserve.START_FRAC * bat.usable_mwh

    def offered(rules: reserve.Rules) -> pd.DataFrame:
        early, late_days = days[days < first], days[days >= first]
        return pd.concat([reserve.offers(p, bid, d, bat, rules, start)
                          for (p, *_), d in zip(parts, (early, late_days))])

    def energy(held: pd.DataFrame | None, rules: reserve.Rules, sizes=tuple(AUCTION)) -> dict:
        result: dict = {k: {} for k in sizes}
        for p, expected, scenario, a in parts:
            within = (None if held is None
                      else reserve.day_limits(expected.index, held, bat, rules, start))
            for k, v in bids.auction_positions(expected, p, a, bat, sizes, scenarios=scenario,
                                               limits=within, workers=16).items():
                result[k].update(v)
        return result

    def value(position: dict) -> pd.Series:
        return pd.Series({d: step_hours(len(q)) * float(
            real[d] @ q - bat.wear_eur_mwh * np.abs(q).sum()) for d, q in position.items()})

    alone = energy(None, reserve.Rules())
    capacity = {(DAY_AHEAD_ONLY, name): 0.0 * value(alone[k]) for k, name in AUCTION.items()}
    day_ahead = {(DAY_AHEAD_ONLY, name): value(alone[k]) for k, name in AUCTION.items()}
    mean_mw = {key: (0.0, 0.0) for key in capacity}
    for name, rules in RESERVE_RULES.items():
        offer = offered(rules)
        held = offer.where(awarded > 0, 0.0)
        positions = energy(held, rules)
        for k, blocks in AUCTION.items():
            capacity[(name, blocks)] = reserve.capacity_revenue(held, awarded, steps)
            day_ahead[(name, blocks)] = value(positions[k])
            mean_mw[(name, blocks)] = held["up"].mean().mean(), held["down"].mean().mean()
        if name == WITH_RESERVE:
            _write(out, "afrr_products", _by_product(offer, held, awarded))

    idle = pd.DataFrame([reserve.without_trading(bid.loc[d].to_numpy(), bat, reserve.Rules(), start)
                         for d in days], days, bid.columns).where(awarded > 0, 0.0)
    key = (RESERVE_ONLY, "no schedule")
    capacity[key] = reserve.capacity_revenue(idle, awarded, steps)
    day_ahead[key], mean_mw[key] = 0.0 * capacity[key], (idle["up"].mean().mean(),
                                                        idle["down"].mean().mean())
    key = (PERFECT, "one schedule")
    known = pd.DataFrame([reserve.decide(real[d], marginal.loc[d].to_numpy(), reserve.blocks(g),
                                         bat, reserve.Rules(), start)
                          for d, g in steps.to_series().groupby(features.delivery_day(steps))
                          if d in real for g in [g.index]], days, bid.columns)
    within = reserve.day_limits(steps, known, bat, reserve.Rules(), start)
    capacity[key] = reserve.capacity_revenue(known, marginal, steps)
    day_ahead[key] = value({d: q - c for d in days for c, q in [
        plan(real[d], bat, dt=step_hours(len(real[d])), limits=within[d])]})
    mean_mw[key] = known["up"].mean().mean(), known["down"].mean().mean()

    names = ["markets", "schedules"]
    _reserve_tables(out, *(pd.DataFrame(x).rename_axis(columns=names)
                           for x in (capacity, day_ahead)),
                    pd.DataFrame(mean_mw, index=["mean_mw_up", "mean_mw_down"]))


def scenario_study(out: Path) -> None:
    """Intraday plans on paths around the forecast against plans on the forecast itself.

    Both know the same mean. The share of the surprises was chosen on 2024, per information;
    2025 checks it, once with hourly schedules and once since the auction trades quarter-hours.
    """
    index = read_netztransparenz(NETZTRANSPARENZ)
    if index is None or "id_aep" not in index:
        raise SystemExit(f"no ID AEP in {NETZTRANSPARENZ}; its SOURCE.md says where to get it")
    bat, f = Battery(), load_features()
    price, until = f["price"], FIRST_DAY.tz_localize(features.BERLIN)
    first = quarters.AUCTION_START.tz_localize(None)
    fc = forecast.forecast_months(f, BURN_IN, MONTHS[1], WEATHER_MODELS)[forecast.MEAN_RUNG]
    fine = quarter_prices(price)
    point, scenario = quarters.follow_slope(fc, price, fine, index["id_aep"], first)
    # no forecast covers 2024, so its positions come from the control without one
    before = price[price.index < until]
    size = max(AUCTION)
    held = {
        CHOOSING: bids.auction_positions(before, before, pd.Timestamp(VALIDATION_YEAR - 1, 4, 1),
                                         bat, (size,), control=True)[size],
        CHECKING: bids.auction_positions(fc, price, FIRST_DAY, bat, (size,))[size],
        LATEST: bids.auction_positions(point, fine, first, bat, (size,),
                                       scenarios=scenario)[size]}
    hourly = intraday.market_frame(price, index["id_aep"], until)
    quarterly = intraday.market_frame(fine, index["id_aep"], until, quarters.AUCTION_START)
    markets = {CHOOSING: (price, *hourly, None), CHECKING: (price, *hourly, None),
               LATEST: (fine, *quarterly, quarters.AUCTION_START)}
    daily, traded = {}, {}
    for period, (paid_at, frame, slopes, restart) in markets.items():
        paths = intraday.surprise_paths(frame, until, restart)
        real = {d: g.to_numpy(float) for d, g in paid_at.groupby(
            features.delivery_day(paid_at.index)) if d in held[period]}
        paid = pd.Series({d: step_hours(len(q)) * float(real[d] @ q)
                          for d, q in held[period].items()})
        for kind in PLANNED_ON_PATHS:
            for share in SHARES:
                day = intraday.trade_year(held[period], frame, kind, slopes, bat, workers=20,
                                          surprises=paths if share else None, share=share)
                daily[(period, kind, share)] = day["trading_eur"] + paid
                traded[(period, kind, share)] = day["traded_mwh"].sum()
    names = ["period", "intraday", "share"]
    d = pd.DataFrame(daily).rename_axis(columns=names)
    d.round(4).to_csv(out / "scenarios_daily_net_revenue_eur.csv", index_label="delivery_day")
    _write(out, "scenarios_intraday", pd.DataFrame({
        "net_revenue_eur": d.sum(), "traded_mwh": pd.Series(traded), "days": d.count()})
        .rename_axis(names))
    _write(out, "scenarios_against_mean", pd.concat(
        {key: evaluate.paired_differences(d[key].dropna(), ON_THE_MEAN)
         for key in d.columns.droplevel("share").unique()}, names=names))


def wear_study(out: Path) -> None:
    """What wear costs and a limit on cycles leave of the auction and of intraday trading.

    Each plan is kept as revenue before wear and energy moved, so that it can be charged with
    another wear cost than the one it was made with.
    """
    index = read_netztransparenz(NETZTRANSPARENZ)
    if index is None or "id_aep" not in index:
        raise SystemExit(f"no ID AEP in {NETZTRANSPARENZ}; its SOURCE.md says where to get it")
    f = load_features()
    price, size = f["price"], max(AUCTION)
    fc = forecast.forecast_months(f, BURN_IN, MONTHS[1], WEATHER_MODELS)[forecast.MEAN_RUNG]
    frame, slopes = intraday.market_frame(price, index["id_aep"],
                                          FIRST_DAY.tz_localize(features.BERLIN))
    real = {d: g.to_numpy(float) for d, g in price.groupby(features.delivery_day(price.index))}
    default = Battery()
    gross, moved, out_of_store = {}, {}, {}
    for wear, cycles in [(w, None) for w in WEAR] + [(default.wear_eur_mwh, c) for c in CYCLES]:
        bat = replace(default, wear_eur_mwh=wear, cycles_per_day=cycles)
        held = bids.auction_positions(fc, price, FIRST_DAY, bat, (size,), workers=16)[size]
        paid = pd.Series({d: float(real[d] @ p) for d, p in held.items()})
        sold = pd.Series({d: np.maximum(p, 0).sum() for d, p in held.items()})
        day = intraday.trade_year(held, frame, "calibrated pattern", slopes, bat, workers=16)
        # every day starts and ends empty, so what was charged follows from what was discharged
        per_mwh = 1 + 1 / (bat.eta_c * bat.eta_d)
        for market, discharged in ((AUCTION_MARKET, sold), (BOTH_MARKETS, day["discharged_mwh"])):
            key = (market, wear, ANY if cycles is None else cycles)
            moved[key] = per_mwh * discharged
            out_of_store[key] = discharged / bat.eta_d / bat.usable_mwh
            gross[key] = (paid if market == AUCTION_MARKET
                          else paid + day["trading_eur"] + wear * moved[key])
    names = ["market", "wear_eur_mwh", "cycles_allowed"]
    daily = pd.concat({"before_wear_eur": pd.DataFrame(gross), "moved_mwh": pd.DataFrame(moved),
                       "cycles": pd.DataFrame(out_of_store)}, axis=1, names=["value", *names])
    daily.round(4).to_csv(out / "wear_daily.csv", index_label="delivery_day")
    _wear_tables(out, daily)


def _wear_tables(out: Path, daily: pd.DataFrame) -> None:
    """The tables that follow from each plan's daily revenue before wear and energy moved."""
    gross, moved, cycles = (daily[k] for k in ("before_wear_eur", "moved_mwh", "cycles"))
    names, default = list(gross.columns.names), Battery().wear_eur_mwh
    made_with = gross.columns.get_level_values("wear_eur_mwh").to_numpy(float)
    net = gross - moved * made_with
    _write(out, "wear", pd.DataFrame({
        "before_wear_eur": gross.sum(), "wear_eur": (moved * made_with).sum(),
        "net_revenue_eur": net.sum(), "cycles_per_day": cycles.mean(),
        "most_cycles_on_a_day": cycles.max(), "days_without_cycle": (cycles < 1e-6).sum()}))
    # what intraday trading adds at each wear cost and limit
    _write(out, "wear_intraday_gain", pd.concat(
        {key: evaluate.paired_differences(pd.DataFrame(
            {AUCTION_ONLY: net[(AUCTION_MARKET, *key)], "gain": net[(BOTH_MARKETS, *key)]}),
            AUCTION_ONLY) for key in net[AUCTION_MARKET].columns},
        names=names[1:]).droplevel(-1))
    rows, limited = {}, {}
    for market in (AUCTION_MARKET, BOTH_MARKETS):
        usual = (market, default, ANY)
        for w in WEAR:
            if w != default:             # planned with the default although wear costs w
                rows[(market, w)] = evaluate.paired_differences(pd.DataFrame({
                    default: gross[usual] - w * moved[usual], w: net[(market, w, ANY)]}),
                    default).iloc[0]
        limited[market] = evaluate.paired_differences(net[market][default], ANY)
    _write(out, "wear_right_against_default", pd.DataFrame(rows).T.rename_axis(names[:2]))
    _write(out, "wear_cycles_against_any", pd.concat(limited, names=[names[0], names[2]]))


def solver_study(out: Path) -> None:
    """Seconds to plan 1 to 7 days on realised prices, in hours and in quarter-hours."""
    f = load_features()
    bat, fine = Battery(), quarter_prices(f["price"])
    first = quarters.AUCTION_START.tz_localize(None)
    starts = pd.date_range(first, f"{VALIDATION_YEAR}-12-24", periods=20).normalize()
    rows = []
    for steps, price in (("hours", f["price"]), ("quarter-hours", fine)):
        day = features.delivery_day(price.index)
        for length in HORIZON_DAYS:
            for start in starts:
                path = price[(day >= start) & (day < start + pd.Timedelta(days=length))]
                dt = 1.0 if steps == "hours" else 0.25
                for solver in solvers.SOLVERS:
                    value, seconds = solvers.solve(path.to_numpy(float), bat, dt, solver)
                    rows.append((steps, length, solver, start.date(), len(path), value, seconds))
    names = ["steps", "horizon_days", "solver"]
    runs = pd.DataFrame(rows, columns=[*names, "first_day", "variables_per_kind",
                                       "net_revenue_eur", "seconds"])
    runs.to_csv(out / "solver_runs.csv", index=False)
    by = runs.groupby(names, sort=False)
    _write(out, "solver_times", pd.DataFrame({
        "median_seconds": by["seconds"].median(), "longest_seconds": by["seconds"].max(),
        "proven": by["net_revenue_eur"].count(), "runs": by.size()}))


def _reserve_tables(out: Path, capacity: pd.DataFrame, day_ahead: pd.DataFrame,
                    mean_mw: pd.DataFrame) -> None:
    """The tables that follow from the daily revenue of both markets, EUR per delivery day.

    Columns are (markets, schedules); mean_mw has the MW held up and down in its two rows.
    """
    total, days = capacity + day_ahead, pd.DatetimeIndex(capacity.index)
    pd.concat({"capacity": capacity, "day-ahead": day_ahead}, axis=1).round(4).to_csv(
        out / "afrr_daily_revenue_eur.csv", index_label="delivery_day")
    _write(out, "afrr_revenue", pd.concat([
        pd.DataFrame({"afrr_capacity_eur": capacity.sum(), "day_ahead_eur": day_ahead.sum(),
                      "net_revenue_eur": total.sum()}),
        mean_mw.T], axis=1).rename_axis(capacity.columns.names))
    wide = {s: total.xs(s, axis=1, level="schedules") for s in AUCTION.values()}
    _write(out, "afrr_against_day_ahead_only", pd.concat(
        {s: evaluate.paired_differences(d, DAY_AHEAD_ONLY) for s, d in wide.items()},
        names=["schedules", "markets"]))
    _write(out, "afrr_against_reserve_only", evaluate.paired_differences(pd.DataFrame({
        RESERVE_ONLY: total[(RESERVE_ONLY, "no schedule")],
        **{s: d[WITH_RESERVE] for s, d in wide.items()}}), RESERVE_ONLY), "schedules")
    most = AUCTION[24]
    _write(out, "afrr_by_quarter", pd.DataFrame({
        "day_ahead_only_eur": wide[most][DAY_AHEAD_ONLY],
        "with_afrr_eur": wide[most][WITH_RESERVE],
        "of_which_capacity_eur": capacity[(WITH_RESERVE, most)]}).groupby(days.quarter).sum(),
        "quarter")


def _bid_rules(average: pd.DataFrame, marginal: pd.DataFrame) -> pd.DataFrame:
    """What one MW offered in every product earns per hour, by bidding rule and year."""
    rules = {"previous day's average": reserve.previous_average(average),
             **{f"best of the last {w} days": reserve.best_recent(marginal, w)
                for w in (7, 14, 28)}}
    rows = {}
    for year in (VALIDATION_YEAR - 1, VALIDATION_YEAR):
        # from February on, so that every rule has a bid on every day of the first year
        days = marginal.loc[f"{year}-02":f"{year}-12"].index
        for name, bid in rules.items():
            paid = reserve.paid(bid, marginal).loc[days]
            rows[(year, name)] = {f"{what}_{way}": x[way].to_numpy().mean()
                                  for way in reserve.DIRECTIONS
                                  for what, x in (("eur_mw_h", paid), ("accepted", paid > 0))}
    return pd.DataFrame(rows).T.rename_axis(["year", "bid"])


def _midnight_levels(price: pd.Series, bid: pd.DataFrame, marginal: pd.DataFrame,
                     bat: Battery) -> pd.DataFrame:
    """The year before the validation year with an empty and a half-full battery at midnight.

    The day-ahead price is taken as known once the awards are, because no forecast covers the
    whole year; the offers read past days only, as everywhere.
    """
    days = pd.date_range(f"{VALIDATION_YEAR - 1}-02-01", f"{VALIDATION_YEAR - 1}-12-31")
    real = {d: g.to_numpy(float) for d, g in price.groupby(features.delivery_day(price.index))}
    awarded, rules, rows = reserve.paid(bid, marginal).loc[days], reserve.Rules(), {}
    for name, frac in (("empty", 0.0), ("half full", 0.5)):
        start = frac * bat.usable_mwh
        held = reserve.offers(price, bid, days, bat, rules, start).where(awarded > 0, 0.0)
        for what, mw in (("day_ahead_only", 0.0 * held), ("with_afrr", held)):
            within = reserve.day_limits(price.index, mw, bat, rules, start)
            rows.setdefault(name, {})[f"{what}_eur"] = float(
                reserve.capacity_revenue(mw, awarded, price.index).sum()
                + sum(settle(*plan(real[d], bat, limits=within[d]), real[d], bat) for d in days))
    return pd.DataFrame(rows).T


def _by_product(offer: pd.DataFrame, held: pd.DataFrame, awarded: pd.DataFrame) -> pd.DataFrame:
    """Mean MW offered and awarded and the mean price of an awarded MW, per product."""
    return pd.DataFrame({
        "offered_mw": offer.mean(), "awarded_mw": held.mean(),
        "eur_mw_h": (held * awarded).sum() / held.sum(),
        "share_of_capacity_revenue_pct": 100 * (held * awarded).sum() / (held * awarded)
        .to_numpy().sum()}).rename_axis(["direction", "block"])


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
    parser.add_argument("study", choices=("ladder", "quantiles", "bids", "intraday", "quarters",
                                          "afrr", "scenarios", "wear", "solvers"))
    parser.add_argument("--out", type=Path, default=ROOT / f"reports/validation_{VALIDATION_YEAR}")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    {"ladder": ladder, "quantiles": quantile_study, "bids": bid_study,
     "intraday": intraday_study, "quarters": quarter_study,
     "afrr": reserve_study, "scenarios": scenario_study,
     "wear": wear_study, "solvers": solver_study}[args.study](args.out)


if __name__ == "__main__":
    main()
