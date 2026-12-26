"""Intraday trading: the plan, what a decision may know, and the money."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from bessbid import intraday
from bessbid.battery import Battery
from bessbid.features import BERLIN, delivery_day

BAT = Battery()
LOSSLESS = Battery(eta_c=1.0, eta_d=1.0, wear_eur_mwh=0.0, soc_min_frac=0.0, soc_max_frac=1.0)


def _level(c, d, bat, start=0.0):
    return start + np.cumsum(intraday.DT * (bat.eta_c * c - d / bat.eta_d))


def _market(start="2024-10-01", end="2025-02-01", seed=0):
    """Hourly day-ahead price and a quarter-hourly index around it, whole Berlin days."""
    hours = pd.date_range(start, end, freq="h", tz=BERLIN, inclusive="left").tz_convert("UTC")
    rng = np.random.default_rng(seed)
    price = pd.Series(80 + 40 * np.sin(np.arange(len(hours)) / 24 * 4 * np.pi)
                      + rng.normal(0, 8, len(hours)), index=hours)
    quarters = pd.date_range(hours[0], periods=4 * len(hours), freq="15min")
    noise = pd.Series(rng.normal(0, 12, len(quarters))).rolling(6, min_periods=1).mean()
    return price, pd.Series(np.repeat(price.to_numpy(), 4) + noise.to_numpy(), index=quarters)


CUT = pd.Timestamp("2025-01-01", tz=BERLIN)
DAY = pd.Timestamp("2025-01-15")


def test_plan_by_hand():
    # Buy 2.5 MWh in each cheap quarter, sell in each dear one: 5 MWh times 90, less 1 per MWh.
    c, d = intraday.replan(np.array([10.0, 10, 100, 100]), np.zeros(4), 0.0, LOSSLESS, 1.0)
    assert np.allclose(c, [10, 10, 0, 0]) and np.allclose(d, [0, 0, 10, 10])


def test_no_trade_when_the_spread_eats_the_gain():
    c, d = intraday.replan(np.array([10.0, 10, 14, 14]), np.zeros(4), 0.0, LOSSLESS, 3.0)
    assert np.allclose(c, 0) and np.allclose(d, 0)


def test_the_position_is_delivered_when_trading_does_not_pay():
    held = np.array([-10.0, -10, 10, 10])
    c, d = intraday.replan(np.full(4, 50.0), held, 0.0, LOSSLESS, 3.0)
    assert np.allclose(d - c, held)


@pytest.mark.parametrize("shift", [0.0, -200.0])
def test_plan_respects_the_battery(shift):
    rng = np.random.default_rng(3)
    for _ in range(5):
        c, d = intraday.replan(rng.normal(60, 60, 96) + shift, np.zeros(96), 0.0, BAT, 3.0)
        level = _level(c, d, BAT)
        assert level.min() > -1e-6 and level.max() < BAT.usable_mwh + 1e-6
        assert abs(level[-1]) < 1e-6
        assert np.minimum(c, d).max() < 1e-5


def test_market_frame_ignores_what_has_not_happened():
    """Everything a decision for hour h reads survives a corruption of the index from h - 1 h."""
    price, index = _market()
    clean, slopes = intraday.market_frame(price, index, CUT)
    for hour in (0, 7, 23):
        h = (DAY + pd.Timedelta(hours=hour)).tz_localize(BERLIN)
        decided = h - pd.Timedelta(hours=intraday.LEAD_H)
        bad = index.where(index.index < decided, 9999.0)
        spoilt, again = intraday.market_frame(price, bad, CUT)
        assert np.array_equal(slopes, again)
        assert spoilt.loc[h, "recent"] == clean.loc[h, "recent"]
        today = delivery_day(clean.index) == DAY
        assert spoilt.loc[today, ["raw", "usual"]].equals(clean.loc[today, ["raw", "usual"]])
        # the check can fail: the quarter-hour just before the decision is read
        late = index.where(index.index < decided - pd.Timedelta(minutes=15), 9999.0)
        assert intraday.market_frame(price, late, CUT)[0].loc[h, "recent"] != clean.loc[h, "recent"]


@pytest.mark.parametrize("kind", intraday.FORECASTS[:-1])
def test_trades_do_not_depend_on_the_future(kind, monkeypatch):
    """The plans for hours up to h stay the same when the index from h - 1 h on is corrupted.

    With the coming hour seen, the plan for h - 1 h reads that hour and so may change; the plans
    before it may not.
    """
    price, index = _market()
    clean, slopes = intraday.market_frame(price, index, CUT)
    hour = 9
    decided = (DAY + pd.Timedelta(hours=hour - intraday.LEAD_H)).tz_localize(BERLIN)
    spoilt, _ = intraday.market_frame(price, index.where(index.index < decided, 500.0), CUT)
    plans, solve = [], intraday.replan

    def record(*args):
        plans.append(solve(*args))
        return plans[-1]

    monkeypatch.setattr(intraday, "replan", record)
    runs = []
    for frame in (clean, spoilt):
        plans.clear()
        g = frame[delivery_day(frame.index) == DAY]
        intraday._one_day(g["price"].to_numpy(), g["raw"].to_numpy(), g["usual"].to_numpy(),
                          g["recent"].to_numpy()[::4], g["id_aep"].to_numpy(), np.zeros(24), kind,
                          slopes, BAT, 3.0)
        runs.append([np.concatenate(p) for p in plans])
    unchanged = hour - intraday.LEAD_H if kind == intraday.SEEN else hour + 1
    for h in range(unchanged):
        assert np.array_equal(runs[0][h], runs[1][h])
    if kind == intraday.SEEN:
        assert not np.array_equal(runs[0][unchanged], runs[1][unchanged])


def test_money_of_a_day_and_the_ceiling():
    price, index = _market()
    frame, slopes = intraday.market_frame(price, index, CUT)
    position = np.zeros(24)
    position[2:4], position[8] = -5.0, 9.0
    result = {k: intraday.trade_year({DAY: position}, frame, k, slopes, BAT, workers=1)
              for k in intraday.FORECASTS}
    best = result["realised index"]["trading_eur"].iloc[0]
    assert all(r["trading_eur"].iloc[0] <= best + 1e-6 for r in result.values())
    # the ceiling, settled by hand from its own plan
    g = frame[delivery_day(frame.index) == DAY]["id_aep"].to_numpy()
    c, d = intraday.replan(g, np.repeat(position, 4), 0.0, BAT, 3.0)
    trade = d - c - np.repeat(position, 4)
    assert best == pytest.approx(0.25 * (g @ trade - 3 * abs(trade).sum() - 3 * (c + d).sum()))


def test_pattern_reads_days_up_to_two_before():
    quarters = pd.date_range("2025-01-01", "2025-03-01", freq="15min", tz=BERLIN,
                             inclusive="left").tz_convert("UTC")
    day = delivery_day(quarters)
    x = pd.Series(day.dayofyear.to_numpy(float), index=quarters)
    p = intraday.pattern(x, days=3)
    assert p[day == pd.Timestamp("2025-02-10")].eq(38).all()       # days 37, 38, 39 of the year
    assert p[day < pd.Timestamp("2025-01-05")].isna().all()


def test_calibration_shrinks_a_pattern_that_is_only_noise():
    """Pure noise with spikes is scaled to almost nothing; a true pattern keeps most of its
    size. Not all of it: the 28-day mean still holds noise, for which some shrinkage is right."""
    quarters = pd.date_range("2024-01-01", "2025-01-01", freq="15min", tz=BERLIN,
                             inclusive="left").tz_convert("UTC")
    rng = np.random.default_rng(1)
    noise = pd.Series(rng.standard_t(2.5, len(quarters)) * 20, index=quarters)
    sawtooth = np.tile([-20.0, -7, 7, 20], len(quarters) // 4)
    only_noise = intraday.calibrated_pattern(noise, CUT).dropna()
    both = intraday.calibrated_pattern(noise + sawtooth, CUT).dropna()
    assert only_noise.std() < 0.25 * intraday.pattern(noise).std()
    truth = pd.Series(sawtooth, index=quarters).reindex(both.index)
    assert 0.75 < (both @ truth) / (truth @ truth) < 1.0


def test_pattern_across_the_clock_changes():
    for start, end in (("2025-03-01", "2025-04-20"), ("2025-10-01", "2025-11-20")):
        quarters = pd.date_range(start, end, freq="15min", tz=BERLIN,
                                 inclusive="left").tz_convert("UTC")
        slot = quarters.tz_convert(BERLIN).hour * 1.0
        p = intraday.pattern(pd.Series(slot, index=quarters), days=7).dropna()
        assert np.allclose(p, p.index.tz_convert(BERLIN).hour, atol=0.6)


def test_missing_days_are_refused():
    price, index = _market()
    frame, slopes = intraday.market_frame(price, index, CUT)
    with pytest.raises(ValueError, match="no intraday index"):
        intraday.trade_year({pd.Timestamp("2025-06-01"): np.zeros(24)}, frame, "day-ahead price",
                            slopes, BAT, workers=1)
