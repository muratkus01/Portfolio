"""Every result in the README against the committed tables, to the precision it prints."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports/validation_2025"
TEXT = " ".join((ROOT / "README.md").read_text(encoding="utf-8").replace("**", "").split())

ROWS = {"last week": "Last week", "linear": "Linear", "LightGBM": "LightGBM",
        "linear with weather": "Linear with weather",
        "LightGBM with weather": "LightGBM with weather",
        "LightGBM with TSO wind and PV": "LightGBM with TSO wind and PV",
        "realised price": "Realised price"}


def _csv(name: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS / f"{name}.csv", index_col=0)


@pytest.mark.parametrize("key, label", ROWS.items())
def test_result_table(key: str, label: str) -> None:
    acc, val = _csv("forecast_accuracy").loc[key], _csv("battery_value").loc[key]
    gate = "yes" if val["known_at_gate"] else "no"
    assert (f"| {label} | {gate} | {acc['mae_eur_mwh']:.2f} | {acc['rank_correlation']:.3f} | "
            f"{val['net_revenue_eur']:,.0f} | {val['capture_pct']:.1f} % |") in TEXT


def test_difference_table() -> None:
    table = _csv("paired_differences").drop(index="realised price")
    for key, r in table.iterrows():
        assert (f"| {ROWS[key]} | {r['difference_eur']:,.0f} | {r['ci_low_eur']:,.0f} to "
                f"{r['ci_high_eur']:,.0f} |") in TEXT


def test_summary() -> None:
    val, acc = _csv("battery_value"), _csv("forecast_accuracy")
    diff, q = _csv("paired_differences"), _csv("quantiles")
    gate = val[val["known_at_gate"]]
    assert gate["net_revenue_eur"].idxmax() == "linear with weather"
    assert f"earns {gate['capture_pct'].max():.1f} % of what perfect" in TEXT
    w = diff.loc["linear with weather"]
    assert (f"worth {w['difference_eur']:,.0f} EUR over the same model without them, for the year "
            f"(95 % interval {w['ci_low_eur']:,.0f} to {w['ci_high_eur']:,.0f} EUR)") in TEXT
    mae = acc["mae_eur_mwh"]
    assert (f"({mae['LightGBM with weather']:.2f} against {mae['linear with weather']:.2f} "
            "EUR/MWh)") in TEXT
    assert f"already earns {val.loc['last week', 'capture_pct']:.1f} %" in TEXT
    below = q["observed_share_below"]
    assert (f"{100 * below[0.1]:.1f} % of hours fall below its 10 % quantile and "
            f"{100 * (1 - below[0.9]):.1f} % above its 90 % quantile") in TEXT
    # the two orderings the text argues from
    for a, b in (("linear", "LightGBM"), ("linear with weather", "LightGBM with weather")):
        assert val.loc[a, "net_revenue_eur"] > val.loc[b, "net_revenue_eur"]
    rho = acc["rank_correlation"]
    assert rho["linear with weather"] > rho["LightGBM with weather"]


def test_bound_without_the_daily_reset() -> None:
    run = json.loads((REPORTS / "run.json").read_text(encoding="utf-8"))
    bound = run["perfect_foresight_without_daily_reset_upper_bound_eur"]
    assert f"earns at most {bound:,.0f} EUR" in TEXT
    assert run["year"] == 2025 and run["first_training_hour_utc"].startswith("2024-02")
