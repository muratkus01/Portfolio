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


def test_scenario_tables_and_statements() -> None:
    gain = _csv("scenarios_against_mean", "period", "intraday", "share")
    net = _csv("scenarios_intraday", "period", "intraday", "share")["net_revenue_eur"]
    blind, seen = "calibrated pattern", "coming hour's index seen"
    chosen_on, year, late = "April to December 2024", "2025", "October to December 2025"
    for kind, known in ((blind, "No"), (seen, "Yes")):
        for share in (0.25, 0.5, 1.0):
            a, b = gain.loc[(chosen_on, kind, share)], gain.loc[(year, kind, share)]
            assert (f"| {known} | {100 * share:.0f} % | {_euro(a)} | {_interval(a)} | "
                    f"{_euro(b)} | {_interval(b)} |") in TEXT
        r = gain.loc[(late, kind, 1.0)]
        assert (f"| {known} | {net[(late, kind, 0.0)]:,.0f} | {_euro(r)} | "
                f"{_interval(r)} |") in TEXT
    # the choice of 2024 is the best one in 2025 as well
    for period in (chosen_on, year, late):
        assert net[period][blind].idxmax() == 0.0 and net[period][seen].idxmax() == 1.0
        assert gain.loc[(period, blind, 1.0), "ci_high_eur"] < 0
        assert gain.loc[(period, seen, 1.0), "ci_low_eur"] > 0
    b, u = gain.loc[(year, seen, 1.0)], gain.loc[(year, blind, 1.0)]
    base = net[(year, seen, 0.0)]
    more = 100 * b["difference_eur"] / base
    assert f"{_euro(b)} EUR on top of {base:,.0f} EUR, or {more:.1f} %" in TEXT
    assert f"it adds {_euro(b)} EUR in 2025 (95 % interval {_interval(b)} EUR)" in TEXT
    assert f"it costs {-u['difference_eur']:,.0f} EUR against a plan on the forecast" in TEXT
    mwh = _csv("scenarios_intraday", "period", "intraday", "share")["traded_mwh"][year][blind]
    assert (f"trades more: {mwh[1.0]:,.0f} instead of {mwh[0.0]:,.0f} MWh in 2025 with full "
            f"surprises. It earned {-u['difference_eur']:,.0f} EUR less") in TEXT
    assert f"at up to {base - net[(year, blind, 0.0)]:,.0f} EUR in 2025" in TEXT


def test_scenario_tables_follow_from_the_daily_one() -> None:
    daily = pd.read_csv(REPORTS / "scenarios_daily_net_revenue_eur.csv", header=[0, 1, 2],
                        index_col=0)
    table = _csv("scenarios_intraday", "period", "intraday", "share")
    assert len(daily.columns) == len(table)
    for (period, kind, share), column in daily.items():
        r = table.loc[(period, kind, float(share))]
        assert column.sum() == pytest.approx(r["net_revenue_eur"], abs=0.1)
        assert column.count() == r["days"]
    # the plans on the forecast alone are those of sections 3 and 4
    for period, name in (("2025", "intraday"), ("October to December 2025", "quarters_intraday")):
        before = _csv(name, "auction", "intraday").loc["24 schedules", "net_revenue_eur"]
        for kind in ("calibrated pattern", "coming hour's index seen"):
            assert table.loc[(period, kind, 0.0), "net_revenue_eur"] == pytest.approx(
                before[kind], abs=1)


WEAR = (0.0, 1.5, 3.0, 6.0, 10.0, 15.0, 20.0, 30.0)
AUCTION_MARKET, BOTH_MARKETS = "day-ahead", "day-ahead and intraday"


def _wear_daily() -> pd.DataFrame:
    return pd.read_csv(REPORTS / "wear_daily.csv", header=[0, 1, 2, 3], index_col=0)


def test_wear_tables() -> None:
    table = _csv("wear", "market", "wear_eur_mwh", "cycles_allowed")
    gain = _csv("wear_intraday_gain", "wear_eur_mwh", "cycles_allowed")
    rows = [(w, "any") for w in WEAR] + [(3.0, c) for c in ("0.5", "1.0", "1.5", "2.0")]
    assert len(gain) == len(rows) and len(table) == 2 * len(rows)
    for key in rows:
        a, b, g = table.loc[(AUCTION_MARKET, *key)], table.loc[(BOTH_MARKETS, *key)], gain.loc[key]
        assert (f"| {key[0]:.1f} | {key[1]} | {a['net_revenue_eur']:,.0f} | "
                f"{a['cycles_per_day']:.2f} | {b['net_revenue_eur']:,.0f} | "
                f"{b['cycles_per_day']:.2f} | {_euro(g)} | {_interval(g)} |") in TEXT
        assert g["difference_eur"] == pytest.approx(
            b["net_revenue_eur"] - a["net_revenue_eur"], abs=0.1)
        assert (g["ci_low_eur"] > 0) == (key != (3.0, "0.5"))
        if key[1] != "any":
            assert max(a["most_cycles_on_a_day"], b["most_cycles_on_a_day"]) < float(key[1]) + 1e-6
    right = _csv("wear_right_against_default", "market", "wear_eur_mwh")
    for w in WEAR:
        if w == 3.0:
            continue
        a, b = right.loc[(AUCTION_MARKET, w)], right.loc[(BOTH_MARKETS, w)]
        assert (f"| {w:.1f} | {_euro(a)} | {_interval(a)} | {_euro(b)} | "
                f"{_interval(b)} |") in TEXT
        for r in (a, b):
            assert r["ci_low_eur"] > 0 if w > 3 else r["ci_low_eur"] < 0 < r["ci_high_eur"]


def test_wear_statements() -> None:
    table = _csv("wear", "market", "wear_eur_mwh", "cycles_allowed")
    gain = _csv("wear_intraday_gain", "wear_eur_mwh", "cycles_allowed")
    usual, dear = (table.loc[(AUCTION_MARKET, w, "any")] for w in (3.0, 15.0))
    g = gain.loc[(15.0, "any")]
    assert (f"the day-ahead revenue falls from {usual['net_revenue_eur']:,.0f} to "
            f"{dear['net_revenue_eur']:,.0f} EUR and the battery makes "
            f"{dear['cycles_per_day']:.2f} instead of {usual['cycles_per_day']:.2f} cycles per "
            f"day. Intraday trading still adds {_euro(g)} EUR then (95 % interval "
            f"{_interval(g)} EUR)") in TEXT
    known = _csv("battery_value")["net_revenue_eur"]     # all forecasts, perfect one included
    assert usual["net_revenue_eur"] - dear["net_revenue_eur"] > known.max() - known.min()
    moved = 18 / 0.95 + 18 * 0.95                        # MWh charged and discharged in a cycle
    assert f"A full cycle moves {moved:.0f} MWh" in TEXT
    assert f"so it costs {3 * moved:.0f} EUR" in TEXT
    price, limit = table.loc[(AUCTION_MARKET, 20.0, "any")], table.loc[(AUCTION_MARKET, 3.0, "1.0")]
    assert f"{price['cycles_per_day']:.2f}" == f"{limit['cycles_per_day']:.2f}" == "1.00"
    assert (f"it earns {price['before_wear_eur']:,.0f} EUR, the limited one "
            f"{limit['before_wear_eur']:,.0f} EUR. With a cost the battery rests on "
            f"{price['days_without_cycle']:.0f} poor days") in TEXT
    assert price["most_cycles_on_a_day"] == pytest.approx(2)
    r = _csv("wear_cycles_against_any", "market", "cycles_allowed").loc[(BOTH_MARKETS, 2.0)]
    assert r["ci_low_eur"] < 0 < r["ci_high_eur"]
    assert (f"({_euro(r)} EUR more than without a limit, 95 % interval "
            f"{_interval(r)} EUR") in TEXT


def test_wear_tables_follow_from_the_daily_one() -> None:
    daily = _wear_daily()
    table = _csv("wear", "market", "wear_eur_mwh", "cycles_allowed")
    gross, moved, cycles = (daily[k] for k in ("before_wear_eur", "moved_mwh", "cycles"))
    assert len(daily) == 365 and len(gross.columns) == len(table)
    net = {}
    for market, wear, allowed in gross.columns:
        key, r = (market, wear, allowed), table.loc[(market, float(wear), allowed)]
        net[key] = gross[key] - float(wear) * moved[key]
        assert net[key].sum() == pytest.approx(r["net_revenue_eur"], abs=0.5)
        assert cycles[key].mean() == pytest.approx(r["cycles_per_day"], abs=1e-4)
    for wear, allowed in gross[AUCTION_MARKET].columns:   # the gain ended in October everywhere
        late = (net[(BOTH_MARKETS, wear, allowed)] - net[(AUCTION_MARKET, wear, allowed)])
        assert late.loc["2025-10-01":].sum() < 0 < late.loc[:"2025-09-30"].sum()
    right = _csv("wear_right_against_default", "market", "wear_eur_mwh")["difference_eur"]
    for (market, wear), value in right.items():
        usual = (market, "3.0", "any")
        planned_with_3 = (gross[usual] - wear * moved[usual]).sum()
        assert value == pytest.approx(
            net[(market, str(wear), "any")].sum() - planned_with_3, abs=0.5)
    # at 3 EUR and without a limit, the plans are those of sections 2 and 3
    assert net[(AUCTION_MARKET, "3.0", "any")].sum() == pytest.approx(
        _csv("bids", "forecast", "blocks").loc[(MEAN, "24"), "net_revenue_eur"], abs=1)
    assert net[(BOTH_MARKETS, "3.0", "any")].sum() == pytest.approx(
        _csv("intraday", "auction", "intraday").loc[(MOST, "calibrated pattern"),
                                                    "net_revenue_eur"], abs=1)


def test_solver_table() -> None:
    runs = pd.read_csv(REPORTS / "solver_runs.csv")
    names = ["steps", "horizon_days", "solver"]
    solvers = ["HiGHS without binaries", "HiGHS", "CBC"]
    median = runs.groupby(names)["seconds"].median()
    table = _csv("solver_times", *names)["median_seconds"]
    pd.testing.assert_series_equal(median.sort_index(), table.sort_index(), check_names=False)
    for steps in ("hours", "quarter-hours"):
        for days in (1, 2, 4, 7):
            cells = [f"{1000 * median[(steps, days, s)]:.0f}" for s in solvers]
            assert f"| {_label(steps)} | {days} | {' | '.join(cells)} |" in TEXT
    assert runs["net_revenue_eur"].notna().all()
    assert (f"All {len(runs)} runs were solved to a proven optimum, the slowest in "
            f"{runs['seconds'].max():.2f} seconds") in TEXT
    value = runs.pivot_table(index=["steps", "horizon_days", "first_day"], columns="solver",
                             values="net_revenue_eur")
    assert ((value["HiGHS"] - value["CBC"]).abs() < 0.005).all()
    assert ((value["HiGHS"] - value["HiGHS without binaries"]).abs() < 0.005).all()


WITH_RESERVE, MOST = "aFRR and day-ahead", "24 schedules"
SCHEDULES = ("fixed volumes", "4 schedules", MOST)
RESERVE_RULES = {WITH_RESERVE: "1 hour, every MW sold once",
                 "no power kept for recharging": "1 hour, each direction on its own",
                 "four hours of energy, no recharging": "4 hours, each direction on its own"}


def _market(name: str) -> str:
    return name if name.startswith("aFRR") else _label(name)


def test_reserve_tables() -> None:
    value = _csv("afrr_revenue", "markets", "schedules")
    gain = _csv("afrr_against_day_ahead_only", "schedules", "markets")
    for (name, schedules), r in value.iterrows():
        if schedules in SCHEDULES[:2]:
            continue
        assert (f"| {_market(name)} | {r['afrr_capacity_eur']:,.0f} | {r['day_ahead_eur']:,.0f} | "
                f"{r['net_revenue_eur']:,.0f} | {r['mean_mw_up']:.2f} | "
                f"{r['mean_mw_down']:.2f} |") in TEXT
    net = value["net_revenue_eur"]
    for s in SCHEDULES:
        g = gain.loc[(s, WITH_RESERVE)]
        assert (f"| {_label(s)} | {net[('day-ahead only', s)]:,.0f} | "
                f"{net[(WITH_RESERVE, s)]:,.0f} | {_euro(g)} | {_interval(g)} |") in TEXT
    for name, rule in RESERVE_RULES.items():
        g = gain.loc[(MOST, name)]
        assert f"| {_market(name)} | {rule} | {_euro(g)} | {_interval(g)} |" in TEXT
    products = _csv("afrr_products", "direction", "block")
    for block in range(6):
        cells = [f"{r['awarded_mw']:.2f} | {r['eur_mw_h']:.2f} | "
                 f"{r['share_of_capacity_revenue_pct']:.1f} %"
                 for r in (products.loc[(way, block)] for way in ("up", "down"))]
        assert f"| {4 * block:02d} to {4 * block + 4:02d} h | {' | '.join(cells)} |" in TEXT
    for quarter, r in _csv("afrr_by_quarter").iterrows():
        assert (f"| {quarter} | {r['day_ahead_only_eur']:,.0f} | {r['with_afrr_eur']:,.0f} | "
                f"{r['of_which_capacity_eur']:,.0f} |") in TEXT
    bid = _csv("afrr_bid_rules", "year", "bid")
    for name in bid.loc[2024].index:
        cells = [f"{bid.loc[(y, name), f'eur_mw_h_{way}']:.2f}" for y in (2024, 2025)
                 for way in ("up", "down")]
        assert f"| {_label(name)} | {' | '.join(cells)} |" in TEXT


def test_reserve_statements() -> None:
    net = _csv("afrr_revenue", "markets", "schedules")["net_revenue_eur"]
    gain = _csv("afrr_against_day_ahead_only", "schedules", "markets").loc[MOST]
    main, four = gain.loc[WITH_RESERVE], gain.loc["four hours of energy, no recharging"]
    assert main["ci_low_eur"] > 0 and four["ci_low_eur"] > 0
    assert (f"{net[(WITH_RESERVE, MOST)]:,.0f} EUR instead of {net[('day-ahead only', MOST)]:,.0f} "
            f"EUR in 2025, a gain of {_euro(main)} EUR (95 % interval {_interval(main)} EUR)"
            ) in TEXT
    assert f"Without one the gain is {_euro(four)} EUR ({_interval(four)} EUR)" in TEXT
    assert f"storage management the gain falls to {_euro(four)} EUR" in TEXT
    assert net[("aFRR only, no energy traded", "no schedule")] > net[("day-ahead only", MOST)]
    top = _csv("afrr_against_reserve_only").loc[MOST]
    assert f"adds {_euro(top)} EUR (95 % interval {_interval(top)} EUR" in TEXT
    more = [net[(m, MOST)] - net[(m, "fixed volumes")] for m in (WITH_RESERVE, "day-ahead only")]
    assert (f"24 schedules earn {more[0]:,.0f} EUR more than fixed volumes, against "
            f"{more[1]:,.0f} EUR without aFRR") in TEXT
    share = _csv("afrr_products", "direction", "block")["share_of_capacity_revenue_pct"]
    assert share.idxmax() == ("down", 3) and f"alone brings {share.max():.1f} %" in TEXT
    front = " ".join((ROOT.parents[1] / "README.md").read_text(encoding="utf-8").split())
    assert f"adds {_euro(main)} EUR to the {net[('day-ahead only', MOST)]:,.0f} EUR" in front
    assert f"and {_euro(four)} EUR if not" in front
    # both settings are the better ones on 2024, the year they were chosen on
    bid = _csv("afrr_bid_rules", "year", "bid").loc[2024]
    for way in ("up", "down"):
        assert bid[f"eur_mw_h_{way}"].idxmax() == "previous day's average"
    level = _csv("afrr_settings_2024")
    with_it, without = level["with_afrr_eur"], level["day_ahead_only_eur"]
    assert with_it.idxmax() == "half full" and without.idxmax() == "empty"
    assert (f"half full earned {with_it['half full']:,.0f} EUR in February to December 2024 and "
            f"empty {with_it['empty']:,.0f} EUR") in TEXT
    assert f"({without['empty']:,.0f} against {without['half full']:,.0f} EUR)" in TEXT


def test_reserve_tables_follow_from_the_daily_one() -> None:
    daily = pd.read_csv(REPORTS / "afrr_daily_revenue_eur.csv", header=[0, 1, 2], index_col=0)
    value = _csv("afrr_revenue", "markets", "schedules")
    assert len(daily) == 365 and len(daily.columns) == 2 * len(value)
    for (part, *key), column in daily.items():
        which = "afrr_capacity_eur" if part == "capacity" else "day_ahead_eur"
        assert column.sum() == pytest.approx(value.loc[tuple(key), which], abs=0.1)
    # without aFRR: section 2 until September, section 4 from October
    def earlier(name: str) -> pd.DataFrame:
        return pd.read_csv(REPORTS / f"{name}.csv", header=[0, 1], index_col=0)

    year = earlier("bids_daily_net_revenue_eur")[MEAN]
    late = earlier("quarters_daily_net_revenue_eur")[SLOPE]
    for size, schedules in zip(("fixed", "4", "24"), SCHEDULES):
        same = year.loc[:"2025-09-30", size].sum() + late[size].sum()
        assert daily[("day-ahead", "day-ahead only", schedules)].sum() == pytest.approx(same, abs=1)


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
