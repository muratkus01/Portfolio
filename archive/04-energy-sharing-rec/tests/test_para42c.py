"""The section 42c EnWG regime: conditions, quarter-hour allocation, balancing groups, prices."""
from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import numpy as np
import pytest

from rec.community import (allocate, break_even_residual_markup, internal_price_window,
                           member_profiles, mechanisms_for, pv_profile, settle, sharing_spread)
from rec.config import REGIMES, RegimeConfig, RunConfig, default_members
from rec.para42c import (RULES, Consumer, Plant, Project, allocate_quarter_hours,
                         balance_by_group, check_project, consumption_keys, project_for,
                         supplier_duties_waived)

TODAY = date(2026, 12, 26)
OK = Project(plant=Plant(kwp=30.0), consumers=(Consumer("a"), Consumer("b")))


def broken(project: Project, on: date = TODAY) -> set[tuple[str, str]]:
    return {(f.rule, f.who) for f in check_project(project, on)}


# ------------------------------------------------------------------ conditions
def test_a_complete_project_has_no_findings():
    assert check_project(OK, TODAY) == []


@pytest.mark.parametrize("change, rule", [
    ({"renewable": False}, "renewable"),
    ({"operator": "public_utility"}, "operator"),
    ({"operator_members_eligible": False}, "operator"),
    ({"mainly_commercial": True}, "not_commercial"),
    ({"metering": "slp"}, "metering_plant"),
    ({"marketing": "feed_in_tariff"}, "direct_marketing"),
    ({"balancing_group": None}, "balancing_group"),
])
def test_each_plant_condition_is_checked(change, rule):
    assert broken(replace(OK, plant=replace(OK.plant, **change))) == {(rule, "plant")}


@pytest.mark.parametrize("change, rule", [
    ({"supply_contract": False}, "supply_contract"),
    ({"key": None}, "sharing_contract"),
    ({"price_ct_kwh": None}, "sharing_contract"),
    ({"balancing_area": "DSO-B"}, "area"),
    ({"metering": "slp"}, "metering_consumer"),
    ({"company": True, "sme": False}, "company_size"),
    ({"informed": False}, "information"),
    ({"free_residual_supplier": False}, "residual_supply"),
    ({"balancing_group": None}, "balancing_group"),
])
def test_each_consumer_condition_is_checked(change, rule):
    p = replace(OK, consumers=(OK.consumers[0], replace(OK.consumers[1], **change)))
    assert broken(p) == {(rule, "b")}


def test_every_rule_is_checked_and_sourced():
    """No rule may sit in the table without a source, or without a check that can fail."""
    assert all(r.url.startswith("https://www.") and r.provision for r in RULES.values())
    bad = Project(
        plant=Plant(kwp=1, renewable=False, operator="x", mainly_commercial=True,
                    metering="slp", marketing="feed_in_tariff", balancing_group=None),
        consumers=(Consumer("a", company=True, sme=False, balancing_area="other",
                            metering="slp", supply_contract=False, key=None, informed=False,
                            free_residual_supplier=False),))
    assert {rule for rule, _ in broken(bad)} == set(RULES)


def test_free_sharing_is_an_agreed_price():
    free = replace(OK, consumers=(Consumer("a", price_ct_kwh=0.0),))
    assert check_project(free, TODAY) == []


def test_area_opens_in_two_steps():
    neighbour = replace(OK, consumers=(Consumer("a", balancing_area="DSO-B"),),
                        adjacent_areas=frozenset({frozenset({"DSO-A", "DSO-B"})}))
    assert broken(OK, date(2026, 5, 31)) == {("area", "a"), ("area", "b")}
    assert broken(OK, date(2026, 6, 1)) == set()
    assert broken(neighbour, date(2028, 5, 31)) == {("area", "a")}
    assert broken(neighbour, date(2028, 6, 1)) == set()
    # adjacent but in another control zone, and same zone but not adjacent
    other_zone = replace(neighbour, consumers=(
        Consumer("a", balancing_area="DSO-B", control_zone="TSO-2"),))
    assert broken(other_zone, date(2028, 6, 1)) == {("area", "a")}
    assert broken(replace(neighbour, adjacent_areas=frozenset()),
                  date(2028, 6, 1)) == {("area", "a")}


@pytest.mark.parametrize("kwp, household, building, waived", [
    (30.0, True, False, True), (30.1, True, False, False),
    (100.0, True, True, True), (100.1, True, True, False), (10.0, False, True, False)])
def test_supplier_duty_thresholds(kwp, household, building, waived):
    assert supplier_duties_waived(kwp, household, building) is waived


# ------------------------------------------------------------------ allocation
def test_allocation_by_hand():
    """Fixed key 50/50, two quarter-hours. The unused part of a's share is not given to b."""
    a = allocate_quarter_hours(np.array([4.0, 1.0]), np.array([[1.0, 5.0], [3.0, 0.2]]),
                               np.array([0.5, 0.5]))
    assert np.allclose(a.shared, [[1.0, 2.0], [0.5, 0.2]])
    assert np.allclose(a.residual, [[0.0, 3.0], [2.5, 0.0]])
    assert np.allclose(a.surplus, [1.0, 0.3])


def test_nothing_carries_over_between_quarter_hours():
    """Equal totals, but never at the same time: nothing is shared. Totals would say 2 kWh."""
    a = allocate_quarter_hours(np.array([2.0, 0.0]), np.array([[0.0], [2.0]]), np.array([1.0]))
    assert a.shared.sum() == 0.0
    assert a.surplus.sum() == a.residual.sum() == 2.0


def test_energy_is_conserved_and_consumption_key_wastes_nothing():
    rng = np.random.default_rng(3)
    g, d = rng.uniform(0, 5, 200), rng.uniform(0, 2, (200, 4))
    d[5] = 0.0
    for keys in (np.full(4, 0.25), consumption_keys(d)):
        a = allocate_quarter_hours(g, d, keys)
        assert np.allclose(a.shared + a.residual, d)
        assert np.allclose(a.shared.sum(axis=1) + a.surplus, g)
        assert (a.shared >= 0).all() and (a.residual >= 0).all()
    assert np.allclose(a.shared.sum(axis=1), np.minimum(g, d.sum(axis=1)))


@pytest.mark.parametrize("g, d, k", [
    ([1.0], [[1.0, 1.0]], [0.6, 0.6]),          # more than the plant delivers
    ([1.0], [[1.0, 1.0]], [-0.1, 0.5]),
    ([1.0], [[1.0, 1.0]], [1.0]),
    ([-1.0], [[1.0, 1.0]], [0.5, 0.5]),
    ([np.nan], [[1.0, 1.0]], [0.5, 0.5]),
    ([1.0, 1.0], [[1.0, 1.0]], [0.5, 0.5]),
])
def test_bad_input_is_refused(g, d, k):
    with pytest.raises(ValueError):
        allocate_quarter_hours(np.array(g), np.array(d), np.array(k))


# ------------------------------------------------------------------ balancing groups
def test_every_kwh_sits_in_exactly_one_group():
    run = RunConfig(days=3, members=default_members(6, 0), regime=REGIMES["para_42c"])
    draw, feed = member_profiles(run) * run.dt, pv_profile(run, 36.0) * run.dt
    a = allocate_quarter_hours(feed, draw, consumption_keys(draw))
    one = balance_by_group(project_for(run.members, 36.0, 8.0), a)
    two = balance_by_group(project_for(run.members, 36.0, 8.0, second_supplier=2), a)
    assert set(one) == {"service-provider"} and not one["service-provider"]["transfer"].any()
    for groups in (one, two):
        assert np.allclose(sum(g["position"] for g in groups.values()), feed - draw.sum(axis=1))
        assert np.allclose(sum(g["transfer"] for g in groups.values()), 0.0)
    # the other supplier has to buy exactly the residual of its two customers
    assert np.allclose(two["other-supplier"]["position"], -a.residual[:, :2].sum(axis=1))


def test_missing_balancing_group_is_refused():
    p = replace(OK, consumers=(Consumer("a", balancing_group=None),))
    a = allocate_quarter_hours(np.ones(1), np.ones((1, 1)), np.array([1.0]))
    with pytest.raises(ValueError):
        balance_by_group(p, a)


# ------------------------------------------------------------------ regime and prices
def test_shared_energy_pays_the_same_charges_as_any_other():
    r = REGIMES["para_42c"]
    assert (r.shared_network_charge, r.shared_levies, r.shared_electricity_tax) == \
        (r.grid_network_charge, r.grid_levies, r.grid_electricity_tax)
    assert r.direct_marketing and r.mieterstrom_surcharge == 0.0


def test_charges_cancel_so_only_the_energy_price_creates_value():
    """With equal charges on both sides, s does not depend on their level."""
    r = REGIMES["para_42c"]
    by_hand = 1.19 * (r.grid_energy + r.grid_margin) - 0.19 * r.internal_price - r.market_value
    assert sharing_spread(r) == pytest.approx(by_hand)
    doubled = replace(r, grid_network_charge=0.17, shared_network_charge=0.17)
    assert sharing_spread(doubled) == pytest.approx(sharing_spread(r))


def _settled(price: float):
    reg = replace(REGIMES["para_42c"], internal_price=price)
    run = RunConfig(days=3, members=default_members(6, 0), regime=reg)
    cons, gen = member_profiles(run), pv_profile(run, 36.0)
    return settle(cons, allocate(gen, cons, "dynamic_proportional", run), gen, run)


def test_price_window_is_where_both_sides_gain():
    low, high = internal_price_window(REGIMES["para_42c"])
    assert low < REGIMES["para_42c"].internal_price < high
    assert _settled(low)["owner_gain"] == pytest.approx(0.0, abs=1e-9)
    assert _settled(high)["consumer_saving"] == pytest.approx(0.0, abs=1e-9)
    assert _settled(low - 0.01)["owner_gain"] < 0 < _settled(low + 0.01)["owner_gain"]
    assert _settled(high + 0.01)["consumer_saving"] < 0


def test_residual_markup_break_even():
    s = _settled(0.08)
    assert s["grid_kwh"] * break_even_residual_markup(s) == pytest.approx(s["consumer_saving"])


def test_only_written_keys_are_allowed():
    run = RunConfig(days=1, members=default_members(4, 0), regime=REGIMES["para_42c"])
    cons, gen = member_profiles(run), pv_profile(run, 20.0)
    assert mechanisms_for(run.regime) == ("static_key", "dynamic_proportional")
    for mech in ("optimisation", "market", "blockchain"):
        with pytest.raises(ValueError):
            allocate(gen, cons, mech, run)
    with pytest.raises(ValueError, match="quarter-hour"):
        allocate(gen, cons, "static_key", run.with_(dt=1.0))


def test_the_parametric_regime_is_gone():
    assert "energy_sharing" not in REGIMES
    with pytest.raises(ValueError):
        RegimeConfig(name="energy_sharing")


# ------------------------------------------------------------------ README
def test_readme_quotes_what_the_model_returns():
    """Section 2 of the README: 20 members, 14 days, seed 0."""
    readme = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    run = RunConfig(days=14, seed=0, members=default_members(20, 0), regime=REGIMES["para_42c"])
    cons, gen = member_profiles(run), pv_profile(run, run.community.shared_pv_kwp)
    for label, mech in (("Static, equal shares", "static_key"),
                        ("By consumption in the quarter-hour", "dynamic_proportional")):
        s = settle(cons, allocate(gen, cons, mech, run), gen, run)
        row = (f"| {label} | {s['shared_kwh']:,.0f} | {s['export_kwh']:,.0f} | "
               f"{s['grid_kwh']:,.0f} | {s['consumer_saving']:.2f} | {s['owner_gain']:.2f} | "
               f"{s['coalition_value']:.2f} |")
        assert row in readme
        assert f"{100 * break_even_residual_markup(s):.2f} ct" in readme
