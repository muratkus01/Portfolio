"""Every result in the README against the committed tables, to the precision it prints."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/validation_2025"
TEXT = " ".join((ROOT / "README.md").read_text(encoding="utf-8").replace("**", "").split())
MEAN = "mean of both with weather"
CONTROL = "no forecast: best schedules of the last days"
OWN_DAYS = "auction's own last days"
SIZES = ["1", "2", "4", "8", "16", "24"]


def _csv(name: str, *index: str) -> pd.DataFrame:
    table = pd.read_csv(REPORTS / f"{name}.csv", dtype={"blocks": str})
    return table.set_index(list(index) if index else table.columns[0])


def _label(name: str) -> str:
    return name[0].upper() + name[1:]


def _euro(row) -> str:
    return f"{row['difference_eur']:,.0f}"


def _interval(row) -> str:
    return f"{row['ci_low_eur']:,.0f} to {row['ci_high_eur']:,.0f}"


def test_forecast_tables() -> None:
    acc, val = _csv("forecast_accuracy"), _csv("battery_value")
    for name, v in val.iterrows():
        gate = "yes" if v["known_at_gate"] else "no"
        assert (f"| {_label(name)} | {gate} | {acc.loc[name, 'mae_eur_mwh']:.2f} | "
                f"{acc.loc[name, 'rank_correlation']:.3f} | {v['net_revenue_eur']:,.0f} | "
                f"{v['capture_pct']:.1f} % |") in TEXT
    for name, r in _csv("paired_differences").drop(index="realised price").iterrows():
        assert f"| {_label(name)} | {_euro(r)} | {_interval(r)} |" in TEXT


def test_bid_tables() -> None:
    share = _csv("bids", "forecast", "blocks")["capture_pct"]
    for name in share.index.get_level_values(0).unique():
        cells = [f"{share[(name, k)]:.1f} %" if (name, k) in share.index else "n/a"
                 for k in ["fixed", *SIZES]]
        assert f"| {_label(name)} | {' | '.join(cells)} |" in TEXT
    gain = _csv("bids_against_fixed_volumes", "forecast", "blocks")
    lead = _csv("bids_by_forecast", "blocks", "forecast")
    control = _csv("bids_against_no_forecast", "blocks", "forecast")
    for k in SIZES:
        g, w, c = gain.loc[(MEAN, k)], lead.loc[(k, MEAN)], control.loc[(k, MEAN)]
        assert (f"| {k} | {_euro(g)} | {_interval(g)} | {_euro(w)} | {_interval(w)} |") in TEXT
        assert f"| {k} | {_euro(c)} | {_interval(c)} |" in TEXT


INTRADAY_ROWS = {
    "day-ahead price": "Day-ahead price, no intraday forecast", "raw pattern":
    "Raw quarter-hour pattern", "calibrated pattern": "Calibrated quarter-hour pattern",
    "with last deviation": "Calibrated pattern and last deviation", "coming hour's index seen":
    "The same, coming hour's index seen", "realised index": "Realised index, whole day"}


def test_intraday_tables() -> None:
    value = _csv("intraday", "auction", "intraday")
    gain = _csv("intraday_against_auction_only", "auction", "intraday")
    only, rule = "no intraday trading", "calibrated pattern"
    v = value.loc[("24 schedules", only)]
    assert (f"| No intraday trading | {v['net_revenue_eur']:,.0f} | n/a | n/a | 0 | "
            f"{v['cycles_per_day']:.2f} |") in TEXT
    assert set(value.index.get_level_values(1)) == {only, *INTRADAY_ROWS}
    for kind, label in INTRADAY_ROWS.items():
        v, g = value.loc[("24 schedules", kind)], gain.loc[("24 schedules", kind)]
        assert (f"| {label} | {v['net_revenue_eur']:,.0f} | {_euro(g)} | {_interval(g)} | "
                f"{v['traded_mwh']:,.0f} | {v['cycles_per_day']:.2f} |") in TEXT
    for spread, r in _csv("intraday_half_spread").iterrows():
        assert (f"| {spread:.1f} | {_euro(r)} | {_interval(r)} | "
                f"{r['traded_mwh']:,.0f} |") in TEXT
    for name, r in _csv("intraday_by_auction").iterrows():
        assert (f"| {_label(name)} | {value.loc[(name, only), 'net_revenue_eur']:,.0f} | "
                f"{value.loc[(name, rule), 'net_revenue_eur']:,.0f} | {_euro(r)} | "
                f"{_interval(r)} |") in TEXT
    alone = value.loc[("no auction", rule), "net_revenue_eur"]
    assert f"| No auction | 0 | {alone:,.0f} | n/a | n/a |" in TEXT
    for period, r in _csv("intraday_by_period").iterrows():
        assert f"| {period} | {r['days']:.0f} | {_euro(r)} | {_interval(r)} |" in TEXT


def test_intraday_statements() -> None:
    gain = _csv("intraday_against_auction_only", "auction", "intraday").loc["24 schedules"]
    rule, raw = gain.loc["calibrated pattern"], gain.loc["raw pattern"]
    period = _csv("intraday_by_period")
    late = period.loc["October to December"]
    assert rule["ci_low_eur"] > 0 and late["ci_high_eur"] < 0
    assert (f"Intraday trading added {_euro(rule)} EUR in 2025 (95 % interval {_interval(rule)} "
            f"EUR), but only until September.") in TEXT
    assert f"the same rule lost {-late['difference_eur']:,.0f} EUR in those three months" in TEXT
    assert period["difference_eur"].sum() == pytest.approx(rule["difference_eur"], abs=0.1)
    assert raw["ci_low_eur"] < 0 < raw["ci_high_eur"]
    assert (f"shows no gain ({_euro(raw)} EUR, interval {_interval(raw)} EUR), although perfect "
            f"knowledge would have added {_euro(gain.loc['realised index'])} EUR") in TEXT
    seen = gain.loc["coming hour's index seen"]
    assert f"somewhere between {_euro(rule)} and {_euro(seen)} EUR" in TEXT
    last = _csv("intraday_against_calibrated_pattern", "auction",
                "intraday").loc[("24 schedules", "with last deviation")]
    assert f"nothing on top ({_euro(last)} EUR, 95 % interval {_interval(last)} EUR" in TEXT
    per_day = _csv("intraday_same_months")["difference_eur_per_day"]
    before, after = (per_day[f"October to December {y}"] for y in (2024, 2025))
    assert (f"added {before:.0f} EUR per day to the control in October to December 2024 and "
            f"{after:.0f} EUR per day in the same months of 2025") in TEXT
    cycles = _csv("intraday", "auction", "intraday").loc["24 schedules", "cycles_per_day"]
    assert (f"{cycles['calibrated pattern']:.2f} full cycles per day instead of "
            f"{cycles['no intraday trading']:.2f}") in TEXT


def test_intraday_tables_follow_from_the_daily_one() -> None:
    daily = pd.read_csv(REPORTS / "intraday_daily_net_revenue_eur.csv", header=[0, 1], index_col=0)
    totals = _csv("intraday", "auction", "intraday")["net_revenue_eur"]
    assert len(daily) == 365 and len(daily.columns) == len(totals)
    for key, column in daily.items():
        assert column.sum() == pytest.approx(totals[key], abs=0.1)
    # the auction-only value is the one the bid study found
    bids = _csv("bids", "forecast", "blocks")["net_revenue_eur"]
    for name, blocks in (("fixed volumes", "fixed"), ("4 schedules", "4"), ("24 schedules", "24")):
        assert totals[(name, "no intraday trading")] == pytest.approx(bids[(MEAN, blocks)], abs=1)


SLOPE = "slope of the hourly prices"


def test_quarter_hour_tables() -> None:
    share = _csv("quarters_bids", "shape", "blocks")["capture_pct"]
    for name in share.index.get_level_values(0).unique():
        cells = [f"{share[(name, k)]:.1f} %" if (name, k) in share.index else "n/a"
                 for k in ["fixed", *SIZES]]
        assert f"| {_label(name)} | {' | '.join(cells)} |" in TEXT
    gain = _csv("quarters_against_hours", "blocks", "shape")
    lead = _csv("quarters_against_no_forecast", "blocks", "shape")
    g = gain.loc[("fixed", SLOPE)]
    assert f"| Fixed volumes | {_euro(g)} | {_interval(g)} | n/a | n/a |" in TEXT
    for k in SIZES:
        g, w = gain.loc[(k, SLOPE)], lead.loc[(k, SLOPE)]
        assert f"| {k} | {_euro(g)} | {_interval(g)} | {_euro(w)} | {_interval(w)} |" in TEXT
    value = _csv("quarters_intraday", "auction", "intraday").loc["24 schedules"]
    after = _csv("quarters_intraday_against_auction_only", "auction",
                 "intraday").loc["24 schedules"]
    for kind, r in after.iterrows():
        assert (f"| {INTRADAY_ROWS[kind]} | {_euro(r)} | {_interval(r)} | "
                f"{value.loc[kind, 'traded_mwh']:,.0f} |") in TEXT


def test_quarter_hour_statements() -> None:
    best = _csv("quarters_perfect_knowledge")["net_revenue_eur"]
    assert (f"would have earned {best['hours']:,.0f} EUR with hourly schedules and "
            f"{best['quarter-hours']:,.0f} EUR with quarter-hourly ones") in TEXT
    corr = _csv("quarters_shape_accuracy")["shape_correlation"]
    assert (f"a correlation of {corr[SLOPE]:.2f} with the realised shape, against "
            f"{corr[OWN_DAYS]:.2f} for the auction's own last days") in TEXT
    gain = _csv("quarters_against_hours", "blocks", "shape")
    many, fixed = gain.loc[("24", SLOPE)], gain.loc[("fixed", SLOPE)]
    assert many["ci_low_eur"] > 0 and fixed["ci_low_eur"] > 0
    assert (f"it added {_euro(many)} EUR with 24 schedules (95 % interval {_interval(many)} EUR) "
            f"and {_euro(fixed)} EUR with fixed volumes ({_interval(fixed)} EUR)") in TEXT
    # what the text says in words
    lead = _csv("quarters_against_no_forecast", "blocks", "shape")
    for name in ("intraday index's pattern", OWN_DAYS):
        assert all(lead.loc[(k, name), "ci_high_eur"] < 0 for k in ("8", "16", "24"))
    after = _csv("quarters_intraday_against_auction_only", "auction", "intraday")
    for kind in ("day-ahead price", "calibrated pattern", "with last deviation"):
        r = after.loc[("24 schedules", kind)]
        assert r["ci_low_eur"] < 0 < r["ci_high_eur"]


def test_quarter_hour_tables_follow_from_the_daily_one() -> None:
    daily = pd.read_csv(REPORTS / "quarters_daily_net_revenue_eur.csv", header=[0, 1], index_col=0)
    bids = _csv("quarters_bids", "shape", "blocks")["net_revenue_eur"]
    intraday = _csv("quarters_intraday", "auction", "intraday")["net_revenue_eur"]
    assert len(daily) == 92 and len(daily.columns) == len(bids) + len(intraday)
    for (name, column), values in daily.items():
        after = name.removeprefix("intraday after ")
        want = bids[(name, column)] if after == name else intraday[(after, column)]
        assert values.sum() == pytest.approx(want, abs=0.1)
    # hourly schedules earn what the bid study found for the same days
    year = pd.read_csv(REPORTS / "bids_daily_net_revenue_eur.csv", header=[0, 1], index_col=0)
    for k in ("fixed", *SIZES):
        same = year.loc[daily.index[0]:, (MEAN, k)].sum()
        assert same == pytest.approx(bids[("hourly schedules", k)], abs=1)


def test_quantile_table() -> None:
    q = _csv("quantiles", "method", "quantile")
    for name in q.index.get_level_values(0).unique():
        cells = [f"{100 * q.loc[(name, a), 'observed_share_below']:.1f} %" for a in (.1, .5, .9)]
        assert (f"| {_label(name)} | {' | '.join(cells)} | "
                f"{q.loc[name]['pinball_eur_mwh'].mean():.2f} |") in TEXT


def test_summary() -> None:
    val = _csv("battery_value")
    share = _csv("bids", "forecast", "blocks")["capture_pct"]
    lead = _csv("bids_by_forecast", "blocks", "forecast")
    control = _csv("bids_against_no_forecast", "blocks", "forecast")
    q = _csv("quantiles", "method", "quantile")["observed_share_below"] * 100
    assert val[val["known_at_gate"]]["net_revenue_eur"].idxmax() == MEAN
    assert val.loc["linear", "net_revenue_eur"] > val.loc["LightGBM", "net_revenue_eur"]
    assert (f"it earns {share[(MEAN, 'fixed')]:.1f} %. Offering four alternative schedules, of "
            f"which the auction executes at most one, raises that to {share[(MEAN, '4')]:.1f} %, "
            f"and 24 schedules raise it to {share[(MEAN, '24')]:.1f} %") in TEXT
    w = lead.loc[("24", MEAN)]
    assert (f"add {_euro(lead.loc[('fixed', MEAN)])} EUR over the plain linear regression. With "
            f"24 schedules they add {_euro(w)} EUR (95 % interval {_interval(w)} EUR)") in TEXT
    many, few = control.loc[("24", MEAN)], control.loc[("4", MEAN)]
    assert many["ci_low_eur"] < 0 < many["ci_high_eur"] and few["ci_low_eur"] > 0
    assert (f"without any forecast, earns {share[(CONTROL, '24')]:.1f} %. The forecast's lead over "
            f"that is {_euro(many)} EUR, and the interval includes zero ({_interval(many)} EUR). "
            f"With four schedules the lead is {_euro(few)} EUR ({_interval(few)} EUR)") in TEXT
    single = _csv("bids_against_fixed_volumes", "forecast", "blocks").loc[(MEAN, "1")]
    assert single["ci_low_eur"] < 0 < single["ci_high_eur"]
    raw, new = (q[(f"LightGBM quantiles, {k}", 0.1)] for k in ("raw", "recalibrated"))
    assert f"({raw:.1f} % of hours below its 10 % quantile). After recalibration" in TEXT
    assert f"on past errors it is {new:.1f} %" in TEXT


def test_bid_tables_follow_from_the_daily_one() -> None:
    daily = pd.read_csv(REPORTS / "bids_daily_net_revenue_eur.csv", header=[0, 1], index_col=0)
    totals = _csv("bids", "forecast", "blocks")["net_revenue_eur"]
    assert len(daily) == 365 and len(daily.columns) == len(totals)
    for key, column in daily.items():
        assert column.sum() == pytest.approx(totals[key], abs=0.1)


def test_bound_without_the_daily_reset() -> None:
    run = json.loads((REPORTS / "run.json").read_text(encoding="utf-8"))
    bound = run["perfect_foresight_without_daily_reset_upper_bound_eur"]
    assert f"earns at most {bound:,.0f} EUR" in TEXT
    assert run["year"] == 2025 and run["first_training_hour_utc"].startswith("2024-02")
