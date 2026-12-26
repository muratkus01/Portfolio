"""Quarter-hourly schedules: same money as hourly ones where they must agree, and no look ahead."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from bessbid import bids, intraday, quarters, scenarios
from bessbid.battery import Battery, plan, settle, state_of_charge, step_hours
from bessbid.features import BERLIN, delivery_day

BAT = Battery()
DAY = pd.Timestamp("2025-11-05")
SAWTOOTH = np.array([-15.0, -5.0, 5.0, 15.0])


def _hours(start="2025-07-01", end="2025-12-01") -> pd.DatetimeIndex:
    return pd.date_range(start, end, freq="h", tz=BERLIN, inclusive="left").tz_convert("UTC")


@pytest.fixture(scope="module")
def market() -> tuple[pd.Series, pd.Series]:
    """Hourly forecast in quarter-hours, and a price that gains a shape on AUCTION_START."""
    index, rng = _hours(), np.random.default_rng(0)
    base = pd.Series(70 + 40 * np.sin(np.arange(len(index)) / 24 * 4 * np.pi), index=index)
    price = quarters.to_quarters(base + rng.normal(0, 15, len(index)))
    late = price.index >= quarters.AUCTION_START
    wobble = quarters.within_hour(pd.Series(rng.normal(0, 4, len(price)), index=price.index))
    return quarters.to_quarters(base), price + late * (np.tile(SAWTOOTH, len(index)) + wobble)


def test_step_length() -> None:
    assert [step_hours(n) for n in (23, 24, 25, 92, 96, 100)] == [1, 1, 1, 0.25, 0.25, 0.25]
    with pytest.raises(ValueError):
        step_hours(48)


def test_flat_hours_earn_the_same_in_either_resolution() -> None:
    price = np.random.default_rng(1).uniform(0, 150, 24)
    hourly = settle(*plan(price, BAT), price, BAT)
    fine = np.repeat(price, 4)
    c, d = plan(fine, BAT, dt=0.25)
    assert settle(c, d, fine, BAT, dt=0.25) == pytest.approx(hourly, abs=1e-4)
    soc = state_of_charge(c, d, BAT, dt=0.25)
    assert soc.min() >= 1 - 1e-5 and soc.max() <= 19 + 1e-5 and soc[-1] == pytest.approx(1)


def test_quarter_hour_plan_by_hand() -> None:
    # lossless, no wear: 2.5 MWh bought at 0 and sold at 100, twice
    bat = Battery(eta_c=1.0, eta_d=1.0, wear_eur_mwh=0.0)
    price = np.array([0.0, 100.0, 0.0, 100.0])
    c, d = plan(price, bat, dt=0.25)
    assert np.allclose(c, [10, 0, 10, 0]) and np.allclose(d, [0, 10, 0, 10])
    assert settle(c, d, price, bat, dt=0.25) == pytest.approx(500)


def test_shape_reads_no_price_after_the_day_before(market) -> None:
    _, price = market
    today = delivery_day(price.index) == DAY
    clean = quarters.own_shape(price)[today]
    spikes = pd.Series(np.random.default_rng(2).normal(0, 500, len(price)), index=price.index)
    dirty = price + spikes.where(delivery_day(price.index) >= DAY, 0.0)
    pd.testing.assert_series_equal(clean, quarters.own_shape(dirty)[today])
    # and the check can fail: the day before is read
    dirty = price + spikes.where(delivery_day(price.index) >= DAY - pd.Timedelta(days=1), 0.0)
    assert not np.allclose(clean, quarters.own_shape(dirty)[today])


def test_shape_finds_the_sawtooth_and_waits_for_enough_days(market) -> None:
    _, price = market
    own = quarters.own_shape(price)
    day = delivery_day(price.index)
    assert np.allclose(own[day == DAY], np.tile(SAWTOOTH, 24), atol=4)
    first = pd.Timestamp("2025-10-01")
    assert own[day < first + pd.Timedelta(days=quarters.MIN_DAYS)].isna().all()
    assert own[day >= first + pd.Timedelta(days=quarters.MIN_DAYS)].notna().all()


def test_shapes_start_with_the_auction_and_keep_the_hourly_mean(market) -> None:
    _, price = market
    index_pattern = pd.Series(np.random.default_rng(3).normal(0, 9, len(price)), index=price.index)
    shapes = quarters.shape_forecasts(price, index_pattern)
    for s in shapes.values():
        assert s.notna().all() and (s[s.index < quarters.AUCTION_START] == 0).all()
        assert np.allclose(s.groupby(s.index.floor("h")).mean(), 0, atol=1e-9)
    # the index's pattern stands in until the auction's own shape exists
    early = delivery_day(price.index) == pd.Timestamp("2025-10-03")
    pd.testing.assert_series_equal(shapes["auction's own last days"][early],
                                   shapes["intraday index's pattern"][early], check_names=False)


def test_offers_read_no_price_after_the_day_before(market) -> None:
    flat, price = market
    shape = quarters.shape_forecasts(price, 0 * price)["auction's own last days"]
    point = flat + shape
    today = delivery_day(price.index) == DAY
    offers = []
    for p in (price, price.where(delivery_day(price.index) < DAY, 1e6)):
        offers.append(bids.offer(point[today], scenarios.error_table(point, p), BAT, 4))
    np.testing.assert_array_equal(*offers)
    for row in offers[0]:
        soc = state_of_charge(row[:96], row[96:], BAT, dt=0.25)
        assert soc.min() >= 1 - 1e-4 and soc.max() <= 19 + 1e-4


@pytest.mark.parametrize("day, steps", [("2025-10-26", 100), ("2025-11-05", 96)])
def test_scenarios_cover_the_clock_change(market, day: str, steps: int) -> None:
    flat, price = market
    today = flat[delivery_day(flat.index) == pd.Timestamp(day)]
    s = scenarios.price_scenarios(today, scenarios.error_table(flat, price))
    assert s.shape == (scenarios.WINDOW_DAYS, steps) and np.isfinite(s).all()


def test_positions_earn_what_the_group_was_paid(market) -> None:
    flat, price = market
    first = pd.Timestamp("2025-11-29")
    held = bids.auction_positions(flat, price, first, BAT, (0, 1, 4), workers=1)
    errors = scenarios.error_table(flat, price)
    for day, position in held[4].items():
        g = delivery_day(flat.index) == day
        real = price[g].to_numpy()
        paid = 0.25 * (real @ position - BAT.wear_eur_mwh * np.abs(position).sum())
        assert paid == pytest.approx(bids.executed(bids.offer(flat[g], errors, BAT, 4), real,
                                                   BAT)[2], abs=1e-2)
    with pytest.raises(ValueError, match="no fixed volumes"):
        bids.auction_positions(flat, price, first, BAT, (0, 1), control=True)


def test_the_intraday_pattern_starts_over_with_the_new_auction(market) -> None:
    """The index keeps its shape; against an auction that has it too, nothing is left."""
    _, price = market
    index = pd.Series(np.tile(SAWTOOTH, len(price) // 4), index=price.index)
    index = index + quarters.to_quarters(price.resample("1h").mean())
    until = pd.Timestamp("2025-09-15", tz=BERLIN)
    frame, _ = intraday.market_frame(price, index, until, quarters.AUCTION_START)
    day = delivery_day(price.index)
    assert frame["usual"][day == pd.Timestamp("2025-09-30")].abs().max() > 14
    gap = (day >= pd.Timestamp("2025-10-01")) & (day <= pd.Timestamp("2025-10-29"))
    assert (frame["usual"][gap] == 0).all()
    assert frame["usual"][day == pd.Timestamp("2025-11-20")].abs().max() < 4


def test_slope_shape_by_hand() -> None:
    # hour 2 lies between 10 and 50: slope 20 per hour, so -7.5, -2.5, 2.5, 7.5
    shape = quarters.slope_shape(np.array([10.0, 20.0, 50.0]))[0]
    assert np.allclose(shape[4:8], [-7.5, -2.5, 2.5, 7.5])
    assert np.allclose(shape[:4], 10 * quarters.OFFSETS_H)
    assert np.allclose(shape[8:], 30 * quarters.OFFSETS_H)


def _slope_market():
    """A price whose shape is twice the straight lines, and an index that has it all along."""
    index, rng = _hours(), np.random.default_rng(5)
    forecast = pd.Series(70 + 40 * np.sin(np.arange(len(index)) / 24 * 4 * np.pi), index=index)
    hourly = forecast + rng.normal(0, 10, len(index))
    fine = quarters.to_quarters(hourly)
    lines = np.concatenate([quarters.slope_shape(g.to_numpy())[0]
                            for _, g in hourly.groupby(delivery_day(index))])
    return forecast, hourly, fine + 2 * lines * (fine.index >= quarters.AUCTION_START), \
        fine + 2 * lines


def test_slope_forecast_recovers_the_factor_and_keeps_paths_coherent() -> None:
    forecast, hourly, price, index = _slope_market()
    first = pd.Timestamp("2025-10-01")
    point, paths = quarters.follow_slope(forecast, hourly, price, index, first)
    for day in (first, pd.Timestamp("2025-10-26"), DAY):
        fc = forecast[delivery_day(forecast.index) == day].to_numpy()
        want = np.repeat(fc, 4) + 2 * quarters.slope_shape(fc)[0]
        assert np.allclose(point[delivery_day(point.index) == day], want, atol=0.6)
        path = paths[day]
        assert path.shape == (scenarios.WINDOW_DAYS, 4 * len(fc))
        means = path.reshape(len(path), len(fc), 4).mean(axis=2)
        assert np.allclose(path, np.repeat(means, 4, axis=1) + 2 * quarters.slope_shape(means),
                           atol=1.5)


@pytest.mark.parametrize("day", ["2025-10-03", "2025-11-05"])
def test_slope_forecast_reads_nothing_after_the_gate(day: str) -> None:
    """Prices from the delivery day on, and the index from the day before on, are corrupted."""
    day = pd.Timestamp(day)
    forecast, hourly, price, index = _slope_market()
    first = pd.Timestamp("2025-10-01")

    def run(cut: pd.Timestamp):
        noise = np.random.default_rng(6)
        spoil = [s + noise.normal(0, 300, len(s)) * (delivery_day(s.index) >= c) for s, c in
                 ((hourly, cut), (price, cut), (index, cut - pd.Timedelta(days=1)))]
        point, paths = quarters.follow_slope(forecast, *spoil, first)
        return point[delivery_day(point.index) == day].to_numpy(), paths[day]

    clean = quarters.follow_slope(forecast, hourly, price, index, first)
    want = clean[0][delivery_day(clean[0].index) == day].to_numpy(), clean[1][day]
    for a, b in zip(want, run(day)):
        np.testing.assert_array_equal(a, b)
    # and the check can fail: one day earlier is read
    assert not np.allclose(want[1], run(day - pd.Timedelta(days=1))[1])
