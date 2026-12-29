"""The loader and the checks, on made-up data whose faults are known."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from heatcool import cli, dairy, faults, quality

C = dairy.CIRCUITS["process cooling"]
PER_FLOW = 1.07


@pytest.fixture()
def week() -> pd.DataFrame:
    """A week of minutes: the pump runs from 06:00 to 18:00, the temperatures wander."""
    t = pd.date_range("2023-06-19", periods=7 * 1440, freq="1min", name="time")
    rng = np.random.default_rng(1)
    runs = (t.hour >= 6) & (t.hour < 18)
    x = pd.DataFrame(index=t)
    x[C.flow] = np.where(runs, 30 + rng.uniform(-3, 3, len(t)), 0.0)
    x[C.cold] = np.where(runs, -3.0, 15.0) + rng.uniform(-0.3, 0.3, len(t))
    x[C.warm] = np.where(runs, -1.0, 13.0) + rng.uniform(-0.3, 0.3, len(t))
    x[C.load] = quality.cooling_load(x, C, PER_FLOW)
    return x


def _limits(week: pd.DataFrame) -> tuple[quality.Limits, pd.DataFrame]:
    reference, rest = cli._split(week)
    return quality.Limits.learn(reference, C), rest


def test_table_is_read_with_german_decimals_and_day_first(tmp_path: Path) -> None:
    path = tmp_path / "x.csv"
    path.write_text("\ufefftimestamp;mdot_HX;t_tur_HX;t_retur_HX;Qdot_from_mdot_HX\n"
                    "06/03/2023 00:00;1,5;-2,25;0;3,6\n", encoding="utf-8")
    x = dairy.read_table(path)
    assert x.index[0] == pd.Timestamp("2023-03-06")
    # `tur` is the cold side of this circuit
    assert x.iloc[0].to_dict() == {C.flow: 1.5, C.cold: -2.25, C.warm: 0.0, C.load: 3.6}
    path.write_text("timestamp;flow\n06/03/2023 00:00;1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unknown columns"):
        dairy.read_table(path)


def test_the_warm_side_has_another_name_in_the_other_circuit() -> None:
    rooms = dairy.CIRCUITS["air conditioning and cold rooms"]
    assert dairy.NAMES["t_tur_AC"] == rooms.warm and dairy.NAMES["t_tur_HX"] == C.cold


def test_spacing_finds_the_readings_behind_straight_lines(week: pd.DataFrame) -> None:
    assert quality.spacing(week[C.warm]) == 1
    for every in (5, 15):
        assert quality.spacing(cli.sampled(week, every, 0)[C.warm]) == every


def test_constant_runs() -> None:
    x = pd.Series([1, 1, 1, 2, np.nan, np.nan, 3, 3.0])
    assert quality.constant_runs(x).tolist() == [3, 3, 3, 1, 0, 0, 2, 2]


def test_heat_per_flow_is_recovered_from_the_loads(week: pd.DataFrame) -> None:
    assert quality.heat_per_flow(week, C) == pytest.approx(PER_FLOW)


def test_missing_time_stamps_are_counted(week: pd.DataFrame) -> None:
    assert quality.missing_minutes(week.index) == 0
    assert quality.missing_minutes(week.index.delete([5, 6, 700])) == 3
    with pytest.raises(ValueError):
        quality.missing_minutes(week.index[[0, 2, 1]])


def test_clean_data_raises_no_objection(week: pd.DataFrame) -> None:
    limits, rest = _limits(week)
    assert not quality.check(rest, C, limits).to_numpy().any()


def test_a_warm_pipe_is_no_fault_while_the_pump_stands_still(week: pd.DataFrame) -> None:
    limits, rest = _limits(week)
    night, day = rest.copy(), rest.copy()
    night.iloc[60:120, night.columns.get_loc(C.warm)] += 20       # 01:00, no flow
    day.iloc[600:660, day.columns.get_loc(C.warm)] += 20          # 10:00, flow
    assert not quality.check(night, C, limits)["out of range"].any()
    assert quality.check(day, C, limits)["out of range"].sum() == 60


@pytest.mark.parametrize("fault, own_meter, check", [
    ("values lost", False, "missing"),
    ("temperature frozen", False, "frozen"),
    ("flow frozen", False, "frozen"),
    ("temperature sensors swapped", False, "wrong direction"),
    ("temperature 1 K too high", True, "balance"),
    ("flow in the wrong unit", True, "balance"),
])
def test_each_fault_is_found_by_its_check(week: pd.DataFrame, fault: str, own_meter: bool,
                                          check: str) -> None:
    limits, rest = _limits(week)
    bad = faults.inject(rest, C, fault, 600, 120, limits.per_flow, own_meter)
    objections = quality.check(bad, C, limits)[check]
    assert objections.iloc[600:720].mean() > 0.9
    assert not objections.drop(objections.index[600:720]).any()
    assert not quality.check(rest, C, limits).to_numpy().any()     # the original is untouched


def test_a_wrong_unit_hides_behind_a_pump_that_runs_at_all_speeds(week: pd.DataFrame) -> None:
    unit = "flow in the wrong unit"
    limits, rest = _limits(week)                    # a pump at nearly constant speed
    assert faults.found(rest, C, limits, unit, 1440, False, 20)[0] == 1.0
    runs = week[C.flow] > 0
    week[C.flow] = np.where(runs, np.random.default_rng(2).uniform(5, 40, len(week)), 0.0)
    week[C.load] = quality.cooling_load(week, C, PER_FLOW)
    limits, rest = _limits(week)
    hidden, wrong = faults.found(rest, C, limits, unit, 1440, False, 20)
    seen, _ = faults.found(rest, C, limits, unit, 1440, True, 20)
    assert (hidden, seen) == (0.0, 1.0) and wrong == pytest.approx(1 - 1 / faults.UNIT)


def test_negative_flow_is_reported(week: pd.DataFrame) -> None:
    limits, rest = _limits(week)
    bad = rest.copy()
    bad.iloc[600, bad.columns.get_loc(C.flow)] = -1.0
    assert quality.check(bad, C, limits)["negative flow"].sum() == 1


def test_sampling_every_minute_changes_nothing(week: pd.DataFrame) -> None:
    pd.testing.assert_frame_equal(cli.sampled(week, 1, 0), week)
    # a straight course survives any sampling
    line = pd.DataFrame({"x": np.arange(100.0)})
    seen = cli.sampled(line, 15, 3).dropna()
    assert np.allclose(seen["x"], line["x"].loc[seen.index]) and seen.index[0] == 3
