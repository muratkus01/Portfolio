"""Scenarios, calibration and exclusive groups: what they may know, and what they may earn."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from bessbid import bids, scenarios
from bessbid.battery import Battery, plan, settle, state_of_charge
from bessbid.features import delivery_day

BAT = Battery()
DAY = pd.Timestamp("2025-04-02")


@pytest.fixture(scope="module")
def series() -> tuple[pd.Series, pd.Series]:
    """A forecast and the price it missed, 110 days that hold the spring clock change."""
    idx = pd.date_range("2024-12-20", "2025-04-09", freq="h", tz="Europe/Berlin",
                        inclusive="left").tz_convert("UTC")
    rng = np.random.default_rng(0)
    shape = 60 + 40 * np.sin(np.arange(len(idx)) * 2 * np.pi / 12)
    forecast = pd.Series(shape + rng.normal(0, 10, len(idx)), index=idx)
    return forecast, forecast + rng.normal(5, 25, len(idx))


def _day(s: pd.Series, day: pd.Timestamp = DAY) -> pd.Series:
    return s[delivery_day(s.index) == day]


def test_offer_reads_no_price_after_the_day_before(series) -> None:
    forecast, price = series
    dirty = price.copy()
    dirty[delivery_day(price.index) >= DAY] = 1e6
    clean = bids.offer(_day(forecast), scenarios.error_table(forecast, price), BAT, 4)
    again = bids.offer(_day(forecast), scenarios.error_table(forecast, dirty), BAT, 4)
    np.testing.assert_array_equal(clean, again)
    # and the check can fail: the day before is read
    dirty[delivery_day(price.index) == DAY - pd.Timedelta(days=1)] = 1e6
    s = scenarios.price_scenarios(_day(forecast), scenarios.error_table(forecast, dirty))
    assert s.max() > 1e5


def test_calibration_reads_no_price_after_the_day_before(series) -> None:
    forecast, price = series
    q = pd.DataFrame({a: forecast + 10 * (a - 0.5) for a in (0.1, 0.5, 0.9)})
    dirty = price.copy()
    dirty[delivery_day(price.index) >= DAY] = 1e6
    pd.testing.assert_frame_equal(_day(scenarios.recalibrate(q, price, DAY)),
                                  _day(scenarios.recalibrate(q, dirty, DAY)))


def test_calibration_widens_quantiles_that_are_too_narrow() -> None:
    idx = pd.date_range("2024-01-01", "2025-01-01", freq="h", tz="Europe/Berlin",
                        inclusive="left").tz_convert("UTC")
    price = pd.Series(np.random.default_rng(1).normal(50, 20, len(idx)), index=idx)
    narrow = pd.DataFrame({0.1: 45.0, 0.9: 55.0}, index=idx)
    q = scenarios.recalibrate(narrow, price, pd.Timestamp("2024-04-10"))
    share = [(price.reindex(q.index) <= q[a]).mean() for a in (0.1, 0.9)]
    assert share == pytest.approx([0.1, 0.9], abs=0.02)


def test_a_day_without_enough_past_errors_is_refused(series) -> None:
    errors = scenarios.error_table(*series)
    with pytest.raises(ValueError, match="past error days"):
        scenarios.past_errors(errors, errors.index[scenarios.WINDOW_DAYS - 1])
    assert len(scenarios.past_errors(errors, errors.index[scenarios.WINDOW_DAYS])) == 90


@pytest.mark.parametrize("day, hours", [("2025-03-30", 23), ("2025-04-02", 24)])
def test_every_offered_schedule_can_be_delivered(series, day: str, hours: int) -> None:
    forecast, price = series
    point = _day(forecast, pd.Timestamp(day))
    group = bids.offer(point, scenarios.error_table(forecast, price), BAT, 8)
    assert group.shape == (8, 2 * hours)
    for row in group:
        c, d = row[:hours], row[hours:]
        soc = state_of_charge(c, d, BAT)
        assert -1e-4 <= min(c.min(), d.min()) and max(c.max(), d.max()) <= BAT.power_mw + 1e-4
        assert 1.0 - 1e-4 <= soc.min() and soc.max() <= 19.0 + 1e-4
        assert soc[-1] == pytest.approx(1.0, abs=1e-4)


def test_the_auction_executes_the_best_schedule_or_none(series) -> None:
    forecast, price = series
    group = bids.offer(_day(forecast), scenarios.error_table(forecast, price), BAT)
    real = _day(price).to_numpy()
    paid = [settle(row[:24], row[24:], real, BAT) for row in group]
    got = bids.executed(group, real, BAT)
    assert got == pytest.approx([max(0.0, *paid[:k]) for k in bids.BLOCKS])
    assert got == sorted(got)                                    # a larger group never earns less
    assert got[-1] <= settle(*plan(real, BAT), real, BAT) + 1e-2   # nor more than perfect knowledge
    assert bids.executed(group, np.full(24, 50.0), BAT) == [0.0] * len(bids.BLOCKS)


def test_greedy_choice_takes_complements_not_the_runner_up() -> None:
    # schedule 1 is second best on average, but 2 pays exactly where 0 does not
    value = np.array([[10.0, 9.0, 0.0], [10.0, 9.0, 0.0], [0.0, 0.0, 6.0]])
    assert bids.choose(value, 2) == [0, 2]
    assert bids.choose(value, 3) == [0, 2]                       # 1 adds nothing any more


def test_control_uses_the_latest_days_first(series) -> None:
    forecast, price = series
    past = scenarios.error_table(0.0 * forecast, price)
    group = bids.recent_plans(_day(price).index, past, BAT, size=3)
    yesterday = _day(price, DAY - pd.Timedelta(days=1)).to_numpy()
    np.testing.assert_allclose(group[0], np.concatenate(plan(yesterday, BAT)), atol=1e-6)


def test_leaving_the_binaries_out_changes_no_result() -> None:
    from dataclasses import replace

    rng = np.random.default_rng(4)
    for _ in range(30):
        price = rng.uniform(BAT.burn_price + 0.1, 150, 24)
        c, d = plan(price, BAT)
        assert np.minimum(c, d).max() <= 1e-6
    # below the threshold the binaries are needed: without them both run at once
    price = np.full(24, BAT.burn_price - 10.0)
    c, d = plan(price, BAT, binary=False)
    assert np.minimum(c, d).max() > 1.0
    assert replace(BAT, wear_eur_mwh=0.0).burn_price == 0.0
