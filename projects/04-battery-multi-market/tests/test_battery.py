"""The battery plan: physics, optimality against brute force, and what forecasts can change."""
from __future__ import annotations

import itertools

import numpy as np
import pytest
from bessbid.battery import Battery, plan, settle, state_of_charge

BAT = Battery()


def _prices(seed: int, hours: int = 24) -> np.ndarray:
    return np.random.default_rng(seed).normal(60.0, 70.0, hours)


@pytest.mark.parametrize("seed", range(8))
def test_plan_respects_every_limit(seed: int) -> None:
    c, d = plan(_prices(seed), BAT)
    soc = state_of_charge(c, d, BAT)
    tol = 1e-6
    assert c.min() >= -tol and d.min() >= -tol
    assert max(c.max(), d.max()) <= BAT.power_mw + tol
    assert soc.min() >= BAT.soc_min_frac * BAT.energy_mwh - tol
    assert soc.max() <= BAT.soc_max_frac * BAT.energy_mwh + tol
    assert soc[-1] == pytest.approx(BAT.soc_min_frac * BAT.energy_mwh, abs=tol)
    assert np.minimum(c, d).max() <= tol          # never both in one hour


def test_plan_matches_a_hand_calculation() -> None:
    # one cheap and one dear hour: charge 10 MW, store 9.5 MWh, sell 9.5 * 0.95 = 9.025 MWh
    c, d = plan(np.array([10.0, 110.0]), BAT)
    assert c == pytest.approx([10.0, 0.0])
    assert d == pytest.approx([0.0, 9.025])
    assert settle(c, d, np.array([10.0, 110.0]), BAT) == pytest.approx(
        9.025 * (110 - 3) - 10 * (10 + 3))


def test_plan_beats_every_schedule_on_a_grid() -> None:
    price = np.array([-40.0, 25.0, 5.0, 90.0])
    best = settle(*plan(price, BAT), price, BAT)
    grid = [(x, 0.0) for x in (0.0, 5.0, 10.0)] + [(0.0, x) for x in (4.5125, 9.025, 10.0)]
    values = []
    for hours in itertools.product(grid, repeat=len(price)):
        c, d = np.array(hours).T
        soc = state_of_charge(c, d, BAT)
        if 1.0 - 1e-9 <= soc.min() and soc.max() <= 19.0 + 1e-9 and abs(soc[-1] - 1.0) < 1e-9:
            values.append(settle(c, d, price, BAT))
    assert len(values) > 5
    assert best >= max(values) - 1e-6


def test_no_forecast_beats_the_realised_price() -> None:
    real = _prices(1)
    best = settle(*plan(real, BAT), real, BAT)
    for seed in range(2, 12):
        assert settle(*plan(_prices(seed), BAT), real, BAT) <= best + 1e-6


def test_a_forecast_wrong_by_a_constant_earns_almost_the_same() -> None:
    """Level errors matter only through the losses; the order of the hours is what pays."""
    real = _prices(3)
    best = settle(*plan(real, BAT), real, BAT)
    assert settle(*plan(real + 5.0, BAT), real, BAT) >= 0.97 * best


def test_scenarios_add_nothing_to_fixed_volumes() -> None:
    """The plan's design argument (docs/12): expected revenue of a fixed schedule is linear in
    the price, so the plan on the mean is optimal over the scenarios as well."""
    scenarios = np.stack([_prices(s) for s in range(20, 40)])
    on_mean = plan(scenarios.mean(axis=0), BAT)
    expected = np.mean([settle(*on_mean, s, BAT) for s in scenarios])
    for s in scenarios:                       # any scenario's own plan does no better on average
        other = plan(s, BAT)
        assert np.mean([settle(*other, x, BAT) for x in scenarios]) <= expected + 1e-6


def test_relaxation_is_an_upper_bound() -> None:
    real = _prices(5) - 80.0                  # many negative hours
    exact = settle(*plan(real, BAT), real, BAT)
    assert settle(*plan(real, BAT, binary=False), real, BAT) >= exact - 1e-6
