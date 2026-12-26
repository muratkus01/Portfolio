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
