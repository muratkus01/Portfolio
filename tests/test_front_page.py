"""The front page's numbers against the tables they come from.

`README.md` ("In one minute") and `README.de.md` quote one result per project. Each must be
what the committed table says, to the precision it prints, so the front page cannot drift from
the projects. Project 02's recovery on synthetic forecasts is quoted from its README's key
results, which `projects/02-*/tests/test_readme_results.py` checks against its CSVs; its
recovery on a real price forecast, and Projects 01 and 03, are read from the CSVs directly.
Offline: this only reads files.
"""
from __future__ import annotations

import re
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
P01 = ROOT / "projects/01-prosumer-pv-bess-mpc-rl"
P02 = ROOT / "projects/02-utility-hybrid-plant-dispatch"
P03 = ROOT / "projects/03-probabilistic-forecast-to-bid"
P04 = ROOT / "projects/04-battery-multi-market/reports/validation_2025"
P05 = ROOT / "projects/05-industrial-heating-cooling/reports"


def _text(name: str) -> str:
    return " ".join((ROOT / name).read_text(encoding="utf-8").replace("**", "").split())


def _fmt(value: float, decimals: int, german: bool) -> str:
    s = f"{value:.{decimals}f}"
    return s.replace(".", ",") if german else s


def p01_capture() -> float:
    table = pd.read_csv(P01 / "reports/rolling_eval_htw_H28/rolling_eval_summary.csv",
                        index_col=0)
    return float(table.loc["B3 NWP PV, SLP load, fitted TV", "capture of B1->B2 %"])


def p02_recovery() -> tuple[str, str]:
    text = " ".join((P02 / "README.md").read_text(encoding="utf-8").replace("**", "").split())
    m = re.search(r"recovers on average (\d+\.\d) % \(January 2025\) and (\d+\.\d) % "
                  r"\(July 2025\)", text)
    assert m, "Project 02's key results no longer state B3's recovery in that sentence"
    return m.group(1), m.group(2)


def p02_recovery_on_price_forecast(window: str) -> tuple[float, float]:
    """Lowest and highest recovery in % over the price forecasts known at gate closure.

    window: the CSV's window, e.g. "2025-01-01_30d".
    """
    table = pd.read_csv(P02 / f"reports/price_forecast_{window}.csv")
    known = table[table["known_at_gate"]].groupby("price_forecast")["recovery"].first()
    assert len(known) == 3
    return 100 * float(known.min()), 100 * float(known.max())


def p03_pinball() -> dict[str, float]:
    table = pd.read_csv(P03 / "reports/test/forecast_by_stage.csv")
    da = table[table["stage"] == "DA"].set_index("rung")["pinball"]
    lgbm = da[da.index.str.startswith("F3")]
    assert len(lgbm) == 3
    return {"F0": float(da["F0 climatology"]), "F3": float(lgbm.median()),
            "F4": float(da["F4 TSO forecast"])}


@pytest.mark.parametrize("name, german", [("README.md", False), ("README.de.md", True)])
def test_front_page_quotes_the_tables(name: str, german: bool) -> None:
    text = _text(name)
    assert f"{_fmt(p01_capture(), 1, german)} %" in text

    jan, jul = (s.replace(".", ",") if german else s for s in p02_recovery())
    joined = "und" if german else "and"
    assert f"{jan} % {joined} {jul} %" in text

    # The recovery on a real forecast stands next to the synthetic one, never left out.
    months = {"2025-01-01_30d": "Januar" if german else "January",
              "2025-07-01_30d": "Juli" if german else "July"}
    for window, month in months.items():
        low, high = (_fmt(v, 1, german) for v in p02_recovery_on_price_forecast(window))
        assert f"{low} {'bis' if german else 'to'} {high} % ({month} 2025)" in text

    pin = p03_pinball()
    assert f"{_fmt(pin['F3'], 2, german)} MW" in text
    assert f"{_fmt(pin['F0'], 2, german)} MW" in text
    assert f"({_fmt(pin['F4'], 2, german)} MW)" in text


def test_the_german_page_is_linked_from_the_front_page() -> None:
    assert "](README.de.md)" in (ROOT / "README.md").read_text(encoding="utf-8")
    assert (ROOT / "README.de.md").exists()


def test_front_page_quotes_the_projects_in_progress() -> None:
    text = _text("README.md")
    gain = pd.read_csv(P04 / "afrr_against_day_ahead_only.csv").query("schedules == '24 schedules'")
    gain = gain.set_index("markets")["difference_eur"]
    alone = pd.read_csv(P04 / "afrr_revenue.csv").set_index(["markets", "schedules"])
    alone = alone.loc[("day-ahead only", "24 schedules"), "net_revenue_eur"]
    assert (f"adds {gain['aFRR and day-ahead']:,.0f} EUR to the {alone:,.0f} EUR a 10 MW battery "
            "earns day-ahead") in text
    assert f"and {gain['four hours of energy, no recharging']:,.0f} EUR if not" in text
    wear = pd.read_csv(P04 / "wear.csv").query("market == 'day-ahead' and cycles_allowed == 'any'")
    wear = wear.set_index("wear_eur_mwh")["net_revenue_eur"]
    assert f"falls from {wear[3.0]:,.0f} to {wear[15.0]:,.0f} EUR" in text
    fault = pd.read_csv(P05 / "data_quality/injected_faults.csv").query(
        "fault == 'flow in the wrong unit' and not load_from_own_meter").set_index("length")
    assert (fault["found"] == 0).all()
    assert f"falsifies {100 * fault.loc['24 hours', 'median_energy_error']:.0f} % of the" in text
    model = pd.read_csv(P05 / "components/chiller_temperature.csv").set_index(["kind", "model"])
    model = model.loc[("Screw", "formula scaled to the nameplate")]
    assert (f"the electricity of {model['machines']:.0f} real screw chillers at other "
            f"temperatures with a median error of {100 * model['median_size']:.1f} %") in text
    ladder = pd.read_csv(P05 / "operation/ladder.csv").set_index("controller")
    base = ladder.loc["fixed setpoint", "cost_eur"]
    gas = ladder.loc["gas boiler, no heat pump", "cost_eur"]
    plan = ladder.loc["rolling plan", "cost_eur"]
    assert f"cuts the energy cost by {100 * (1 - base / gas):.0f} %" in text
    more = 100 * (1 - plan / base)
    assert f"Planning its operation every hour saves another {more:.1f} %" in text
    peak = pd.read_csv(P05 / "peak/demand_charge.csv").set_index(
        ["charge_eur_per_kw", "controller", "limit"])["cost_eur"].loc[181.32]
    setpoint = peak["fixed setpoint"]
    limit_saves = setpoint["no limit"] - setpoint["chosen on 2024"]
    assert limit_saves > setpoint["no limit"] - peak["rolling plan"]["no limit"] > 0
    assert "With a peak charge of 181 EUR per kW and year, a limit on the site's" in text
