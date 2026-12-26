"""The front page's numbers against the tables they come from.

`README.md` ("In one minute") and `README.de.md` quote one result per project. Each must be
what the committed table says, to the precision it prints, so the front page cannot drift from
the projects. Project 02's recovery is quoted from its README's key results, which
`projects/02-*/tests/test_readme_results.py` checks against its CSVs; Projects 01 and 03 are
read from their CSVs directly. Offline: this only reads files.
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

    pin = p03_pinball()
    assert f"{_fmt(pin['F3'], 2, german)} MW" in text
    assert f"{_fmt(pin['F0'], 2, german)} MW" in text
    assert f"({_fmt(pin['F4'], 2, german)} MW)" in text


def test_the_german_page_is_linked_from_the_front_page() -> None:
    assert "](README.de.md)" in (ROOT / "README.md").read_text(encoding="utf-8")
    assert (ROOT / "README.de.md").exists()
