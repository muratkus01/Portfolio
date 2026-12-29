"""The tables: scores and intervals on data whose answer is known."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from bessbid import evaluate
from bessbid.battery import Battery
from bessbid.forecast import QUANTILES


@pytest.fixture(scope="module")
def price() -> pd.Series:
    idx = pd.date_range("2025-03-23", "2025-04-06", freq="h", tz="Europe/Berlin",
                        inclusive="left").tz_convert("UTC")      # holds the 23-hour day
    return pd.Series(np.random.default_rng(0).normal(60, 50, len(idx)), index=idx)


def test_perfect_forecast_scores_perfectly(price: pd.Series) -> None:
    fc = pd.DataFrame({"last week": -price, "realised price": price})
    acc = evaluate.accuracy(fc, price)
    assert acc.loc["realised price", "mae_eur_mwh"] == 0
    assert acc.loc["realised price", "rank_correlation"] == pytest.approx(1.0)
    assert acc.loc["last week", "rank_correlation"] == pytest.approx(-1.0)
    daily = evaluate.daily_value(fc, price, Battery())
    assert len(daily) == 14
    table = evaluate.value_table(daily, Battery())
    assert table.loc["realised price", "capture_pct"] == pytest.approx(100.0)
    assert table.loc["last week", "net_revenue_eur"] < 0


def test_interval_holds_the_difference_and_is_a_point_for_a_constant_one() -> None:
    rng = np.random.default_rng(1)
    base = pd.Series(rng.normal(1000, 200, 365))
    daily = pd.DataFrame({"linear": base, "last week": base - 10.0,
                          "LightGBM": base + rng.normal(5, 100, 365)})
    t = evaluate.paired_differences(daily)
    assert t.loc["last week", ["ci_low_eur", "difference_eur", "ci_high_eur"]].tolist() == (
        pytest.approx([-3650.0] * 3))
    row = t.loc["LightGBM"]
    assert row["ci_low_eur"] < row["difference_eur"] < row["ci_high_eur"]
    assert t.loc["last week", "days_worse"] == 365


def test_true_quantiles_are_calibrated() -> None:
    idx = pd.date_range("2025-01-01", periods=20000, freq="h", tz="UTC")
    u = np.random.default_rng(2).uniform(0, 1, len(idx))
    q = pd.DataFrame({a: np.full(len(idx), a) for a in QUANTILES}, index=idx)
    t = evaluate.quantile_table(q, pd.Series(u, index=idx))
    assert np.abs(t["observed_share_below"] - np.array(QUANTILES)).max() < 0.02
