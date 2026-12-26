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
