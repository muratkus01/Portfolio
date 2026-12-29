"""The component models: against the paper's other equations, physics and hand calculations."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from heatcool import chillers, validation
from heatcool import components as c

LIFTS = np.arange(10, 79, 1.0)


def test_heat_pump_formula_agrees_with_the_papers_two_others() -> None:
    """Equations 4-7 and 4-8 were fitted on the same points; a typing error would show here."""
    cop = c.heat_pump_cop(60 - LIFTS, 60.0, strict=False)
    power = 10.204 * np.exp(-0.023347 * LIFTS)
    square = 0.0011651 * LIFTS ** 2 - 0.19041 * LIFTS + 9.7522
    ok = np.isfinite(cop)
    assert ok.sum() > 50
    for other in (power, square):                        # the three part ways at small lifts
        assert np.abs(cop - other)[ok & (LIFTS >= 12)].max() < c.SIGMA
        assert np.abs(cop - other)[ok].max() < 0.35


def test_no_machine_beats_carnot() -> None:
    source = np.array([-10.0, 0, 20, 35, 55])
    sink = 65.0
    carnot = (sink + c.KELVIN) / (sink - source)
    cop = c.heat_pump_cop(source, sink)
    assert np.all((cop > 1) & (cop < carnot))
    assert np.all(np.diff(cop) > 0)                      # a warmer source always helps


@pytest.mark.parametrize("source, sink", [(-11, 40), (60, 90), (20, 100), (30, 35), (-10, 70)])
def test_outside_the_range_of_validity(source: float, sink: float) -> None:
    with pytest.raises(ValueError, match="range"):
        c.heat_pump_cop(source, sink)
    assert np.isnan(c.heat_pump_cop(source, sink, strict=False))


def test_a_chiller_rejects_cooling_and_electricity() -> None:
    cold, heat = c.chiller_cop(5, 35), c.heat_pump_cop(5, 35)
    assert heat == pytest.approx(cold + 1)               # per unit of electricity


def test_part_load_line() -> None:
    line = c.PartLoad(standby=0.1, lowest=0.2)
    assert line.power([0, 0.5, 1.0], 200).tolist() == pytest.approx([0, 110, 200])
    for load in (0.1, 1.1, -0.5):
        with pytest.raises(ValueError):
            line.power(load)


def test_free_cooling() -> None:
    # water from 12 to 6 degrees, dry cooler 5 K above the outdoor temperature
    share = c.free_cooling_share([-5, 1, 4, 7, 20], 6, 12)
    assert share.tolist() == pytest.approx([1, 1, 0.5, 0, 0])
    with pytest.raises(ValueError):
        c.free_cooling_share(0, 12, 6)


def test_tank_geometry_and_decay_by_hand() -> None:
    tank = c.Tank(volume_m3=np.pi / 2)                   # 1 m wide, 2 m high
    assert tank.area_m2 == pytest.approx(2.5 * np.pi)
    assert tank.loss_w_per_k == pytest.approx(2.5 * np.pi / (2.5 + 0.125))
    # step by step in seconds, the same loss as in one hour's step
    level, k = 1.0, tank.loss_w_per_k / 1000 / tank.capacity_kwh_per_k / 3600
    for _ in range(3600):
        level -= k * level
    assert tank.decay_per_hour() == pytest.approx(1 - level, rel=1e-3)


def test_eu_limit_for_tanks() -> None:
    assert c.standing_loss_limit_w(1000) == pytest.approx(16.66 + 8.33 * 10 ** 1.2)
    with pytest.raises(ValueError):
        c.standing_loss_limit_w(2500)
    # more insulation always loses less
    losses = validation.tank_losses().drop(columns="allowed_w").to_numpy()
    assert np.all(np.diff(losses, axis=1) < 0) and np.all(np.diff(losses, axis=0) > 0)


def _machine(name: str = "A", standby: float = 0.2, factor: float = 1.0) -> chillers.Machine:
    """A made-up chiller that follows the formula, times a factor, with a straight part load."""
    x = np.linspace(4, 9, 6)
    y = np.linspace(22, 34, 6)
    xx, yy = (v.ravel() for v in np.meshgrid(x, y))
    kw, flows = 500.0, (0.02, 0.025)

    def outer(cop):
        return xx + kw / (flows[0] * 4186), yy + kw * (1 + 1 / cop) / (flows[1] * 4186)

    cop = np.full(len(xx), 5.0)
    for _ in range(50):                                  # the outlet depends on the COP
        cop = factor * c.chiller_cop(*outer(cop))
    terms = np.column_stack([np.ones_like(xx), xx, xx ** 2, yy, yy ** 2, xx * yy])
    at = int(np.argmin(np.abs(xx - 7) + np.abs(yy - 29)))
    eir = np.linalg.lstsq(terms, cop[at] / cop, rcond=None)[0]
    return chillers.Machine(name, "Screw", kw, cop[at], (xx[at], yy[at]), flows,
                            np.array([1.0, 0, 0, 0, 0, 0]), eir,
                            np.array([standby, 1 - standby, 0.0]), (4, 9), (22, 34), 0.2)


def test_validation_finds_the_model_a_machine_was_made_with() -> None:
    errors = validation.temperature_errors([_machine(factor=1.3)])
    size = validation.summary(errors, ["model"])["median_size"]
    assert size[validation.SCALED] < 0.002               # knows the nameplate: right everywhere
    assert size[validation.FORMULA] == pytest.approx(0.3, abs=0.01)  # needs less electricity
    assert size[validation.CONSTANT] > 0.05
    assert errors.groupby("model").size().nunique() == 1  # every model on the same points


def test_standby_is_recovered_and_judged_on_other_machines() -> None:
    assert validation.fit_standby([_machine(standby=0.2)]) == pytest.approx(0.2)
    errors = validation.part_load_errors([_machine("A", 0.1), _machine("B", 0.3)])
    others = errors[errors["model"] == "line fitted on the other machines"]
    assert others.groupby("machine")["standby"].first().to_dict() == pytest.approx(
        {"A": 0.3, "B": 0.1})
    own = errors[errors["model"] == "line fitted on the machine itself"]
    assert own["error"].abs().max() < 1e-9


def test_reader_takes_curves_by_name_and_skips_autosized_machines(tmp_path: Path) -> None:
    def entry(name: str, size: str) -> str:
        return (f"Chiller:Electric:EIR,\n ElectricEIRChiller {name}, !- Name\n {size}, 5.0, 6.0,"
                f" 25.0, 0.01, 0.02,\n {name} CAP, {name} EIR, {name} PLR, 0.1, 1.0, 1.0, 0.1;\n")

    curves = "".join(
        f"Curve:Biquadratic, X {part}, {first}, 0, 0, 0, 0, 0, 4, 9, 20, 30;\n"
        for part, first in (("EIR", 1.0), ("CAP", 1.1)))
    path = tmp_path / "c.idf"
    path.write_text("! ElectricEIRChiller X   Screw   500 (142)   5.0   Slide Valve\n"
                    "! ElectricEIRChiller Y   Screw   Autosize   5.0   NA\n"
                    + entry("X", "500000") + entry("Y", "Autosize") + curves
                    + "Curve:Quadratic, X PLR, 0.1, 0.9, 0.0, 0.25, 1.0;\n")
    (m,) = chillers.read(path)
    assert (m.name, m.kind, m.kw, m.lowest) == ("X", "Screw", 500.0, 0.25)
    assert m.cooling(6, 25) == pytest.approx(550) and m.full_load_cop(6, 25) == 5.0
    assert m.power_share(0.5) == pytest.approx(0.55)
    entering, leaving = m.outer_temperatures(6.0, 25.0)
    assert entering == pytest.approx(6 + 550 / 41.86)
    assert leaving == pytest.approx(25 + 550 * 1.2 / 83.72)
