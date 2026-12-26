"""aFRR capacity: what a reservation keeps free, what is offered, and what may be read for it."""
import itertools

import numpy as np
import pandas as pd
import pytest

from bessbid import bids, reserve
from bessbid.battery import Battery, plan, settle, state_of_charge

BAT = Battery()
HALF = reserve.START_FRAC * BAT.usable_mwh
HOURS = np.arange(24) // 4
NONE = np.zeros(6)


def held(**mw):
    """MW per block for one direction, e.g. held(b2=5)."""
    out = np.zeros(6)
    for name, value in mw.items():
        out[int(name[1:])] = value
    return out


def table(values, days):
    columns = pd.MultiIndex.from_product([reserve.DIRECTIONS, range(6)])
    return pd.DataFrame(values, days, columns, dtype=float)


def test_a_reservation_keeps_its_energy_and_its_power():
    lim = reserve.limits(held(b2=4), held(b2=3), HOURS, BAT, reserve.Rules(), HALF)
    inside = np.arange(8, 12)
    assert np.allclose(lim.charge_max[inside], 3) and np.allclose(lim.discharge_max[inside], 3)
    # one hour of 4 MW, and room for one hour of 3 MW, from the end of the hour before
    assert np.allclose(lim.level_min[7:12], 4 / 0.95) and lim.level_min[6] == lim.level_min[12] == 0
    assert np.allclose(lim.level_max[7:12], 18 - 3 * 0.95) and lim.level_max[12] == 18


def test_without_recharge_power_each_direction_blocks_only_its_own():
    rules = reserve.Rules(recharge_power=False)
    lim = reserve.limits(held(b2=4), held(b2=3), HOURS, BAT, rules, HALF)
    assert lim.charge_max[8] == 7 and lim.discharge_max[8] == 6


def test_a_small_reservation_keeps_a_quarter_hour_of_the_full_power():
    lim = reserve.limits(held(b2=1), NONE, HOURS, BAT, reserve.Rules(), HALF)
    assert lim.level_min[9] == pytest.approx(2.5 / 0.95)


@pytest.mark.parametrize("up, down, start", [
    (held(b2=6), held(b2=5), HALF),          # 11 MW of a 10 MW battery
    (held(b0=5), NONE, 0.0),                 # nothing stored at midnight
    (NONE, held(b0=10), 18.0)])              # no room at midnight
def test_reservations_the_battery_cannot_hold_are_refused(up, down, start):
    with pytest.raises(ValueError):
        reserve.limits(up, down, HOURS, BAT, reserve.Rules(), start)


def test_schedules_leave_the_reserve_available_at_every_moment():
    """Checked against the physics, not against `Limits`: from every step's end the battery can
    deliver or absorb what it sold for an hour."""
    rng = np.random.default_rng(0)
    up, down = held(b1=3, b4=6), held(b1=2, b3=7, b4=1)
    lim = reserve.limits(up, down, HOURS, BAT, reserve.Rules(), HALF)
    for _ in range(20):
        c, d = plan(rng.normal(60, 60, 24), BAT, limits=lim)
        level = HALF + state_of_charge(c, d, BAT) - BAT.energy_mwh * BAT.soc_min_frac
        assert level[-1] == pytest.approx(HALF)
        around = np.r_[HALF, level]
        for t in range(24):
            for moment in around[t:t + 2]:
                assert moment * 0.95 >= up[HOURS[t]] - 1e-6
                assert (18 - moment) / 0.95 >= down[HOURS[t]] - 1e-6
            assert abs(d[t] - c[t]) + up[HOURS[t]] + down[HOURS[t]] <= 10 + 1e-6
            assert min(c[t], d[t]) < 1e-6


def test_the_offer_beats_every_other_on_a_grid():
    """One block, prices for one day: compare with every pair of whole MW."""
    price = 60 + 50 * np.sin(np.arange(24) / 24 * 4 * np.pi)
    bid = np.zeros(12)
    bid[4], bid[10] = 12.0, 9.0                  # only the evening block is sold
    rules = reserve.Rules()

    def worth(u, w):
        lim = reserve.limits(held(b4=u), held(b4=w), HOURS, BAT, rules, HALF)
        return 4 * (12 * u + 9 * w) + settle(*plan(price, BAT, limits=lim), price, BAT)

    best = max(worth(u, w) for u, w in itertools.product(range(11), repeat=2) if u + w <= 10)
    offer = reserve.decide(price, bid, HOURS, BAT, rules, HALF)
    assert offer[[0, 1, 2, 3, 5, 6, 7, 8, 9, 11]].sum() == 0
    assert worth(offer[4], offer[10]) == pytest.approx(best, rel=2e-3)


def test_nothing_is_offered_where_it_pays_nothing_or_no_bid_exists():
    bid = np.r_[np.nan, np.zeros(5), np.full(6, 20.0)]
    offer = reserve.decide(np.full(24, 50.0), bid, HOURS, BAT, reserve.Rules(), HALF)
    assert offer[:6].sum() == 0 and offer[6:].min() >= 9


def test_the_group_always_executes_one_schedule_if_idling_breaks_the_reservation():
    # 10 MW need 10.5 MWh, more than the half-full battery holds
    lim = reserve.limits(held(b4=10), NONE, HOURS, BAT, reserve.Rules(), HALF)
    assert not lim.idle
    flat = np.full(24, 50.0)                     # trading loses money at every hour
    group = bids.best_group(flat, flat[None] + 1, BAT, 4, lim)
    sold = bids.executed_schedule(group, flat, BAT, lim.idle)
    assert np.abs(sold).sum() > 0
    assert np.abs(sold[16:20]).max() < 1e-6
    free = reserve.limits(NONE, NONE, HOURS, BAT, reserve.Rules(), HALF)
    assert free.idle and not np.abs(bids.executed_schedule(group, flat, BAT, True)).any()


def test_payment_is_the_own_bid_up_to_the_marginal_price():
    days = pd.date_range("2025-03-01", periods=2)
    bid, marginal = table(5.0, days), table(5.0, days)
    marginal.iloc[1] = 4.99
    assert reserve.paid(bid, marginal).to_numpy().tolist() == [[5.0] * 12, [0.0] * 12]


def test_capacity_revenue_counts_the_real_hours_of_the_clock_change_days():
    index = pd.date_range("2025-03-30", "2025-03-31", freq="h", tz="Europe/Berlin",
                          inclusive="left").tz_convert("UTC")
    day = pd.DatetimeIndex(["2025-03-30"])
    one = table(0.0, day)
    one[("up", 0)] = 2.0
    price = table(10.0, day)
    assert reserve.capacity_revenue(one, price, index).iloc[0] == 2 * 10 * 3
    quarter = pd.date_range("2025-10-26", "2025-10-27", freq="15min", tz="Europe/Berlin",
                            inclusive="left").tz_convert("UTC")
    day = pd.DatetimeIndex(["2025-10-26"])
    assert reserve.capacity_revenue(one.set_axis(day), price.set_axis(day), quarter).iloc[0] == 100


def test_the_best_recent_bid_by_hand():
    days = pd.date_range("2025-01-01", periods=4)
    marginal = table(np.array([[2.0], [10.0], [6.0], [99.0]]) * np.ones(12), days)
    bid = reserve.best_recent(marginal, 3)
    assert bid.iloc[:3].isna().all(axis=None)
    assert (bid.iloc[3] == 6.0).all()            # 2 x 3 days, 6 x 2 days, 10 x 1 day


def test_without_trading_fills_the_better_direction():
    bid = np.r_[np.full(6, 10.0), np.full(6, 1.0)]
    mw = reserve.without_trading(bid, BAT, reserve.Rules(), HALF)
    assert (mw[:6] == 8).all() and (mw[6:] == 2).all()   # 8 MW is what 9 MWh can back for an hour


def test_offers_read_nothing_from_the_delivery_day_on():
    index = pd.date_range("2025-01-01", "2025-02-05", freq="h", tz="Europe/Berlin",
                          inclusive="left").tz_convert("UTC")
    rng = np.random.default_rng(1)
    price = pd.Series(60 + 40 * np.sin(np.arange(len(index)) / 24 * 2 * np.pi)
                      + rng.normal(0, 15, len(index)), index)
    days = pd.date_range("2025-01-01", "2025-02-04")
    average = table(rng.uniform(1, 30, (len(days), 12)), days)
    day = pd.DatetimeIndex(["2025-02-03"])

    def offered(p, a, on=day):
        return reserve.offers(p, reserve.previous_average(a), on, BAT, reserve.Rules(), HALF, 1)

    late_price, late_average = price.copy(), average.copy()
    late_price[late_price.index >= pd.Timestamp("2025-02-03", tz="Europe/Berlin")] = 999.0
    late_average.loc["2025-02-03":] = 999.0
    pd.testing.assert_frame_equal(offered(price, average), offered(late_price, late_average))
    # the check can fail: the day after does read them
    after = pd.DatetimeIndex(["2025-02-04"])
    assert not offered(price, average, after).equals(offered(late_price, late_average, after))
