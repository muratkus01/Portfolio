"""The component models against published curves of real machines."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .chillers import Machine
from .components import KELVIN, Tank, chiller_cop, standing_loss_limit_w

GRID = 5                                        # points per temperature axis of a machine
FORMULA, SCALED = "formula as published", "formula scaled to the nameplate"
CARNOT, CONSTANT = "fixed share of Carnot, from the nameplate", "nameplate COP, no temperature"


def temperature_errors(machines: list[Machine]) -> pd.DataFrame:
    """Error of the full-load electricity over each machine's own temperature range.

    One row per model, machine and temperature pair inside the formula's range. Except for the
    formula as published, a model knows one number of the machine: its COP at the reference point.
    """
    rows = []
    for m in machines:
        x, y = (v.ravel() for v in np.meshgrid(np.linspace(*m.x_range, GRID),
                                               np.linspace(*m.y_range, GRID)))
        water_in, condenser_out = m.outer_temperatures(x, y)
        true = m.full_load_cop(x, y)
        formula = chiller_cop(water_in, condenser_out, strict=False)

        def at_reference(model):
            return m.full_load_cop(*m.reference) / model(*m.reference)

        def carnot(x, y):
            return (x + KELVIN) / (m.outer_temperatures(x, y)[1] - x)

        def published(x, y):
            return chiller_cop(*m.outer_temperatures(x, y), strict=False)

        cops = {FORMULA: formula, SCALED: formula * at_reference(published),
                CARNOT: carnot(x, y) * at_reference(carnot),
                CONSTANT: np.full_like(true, m.cop)}
        # the same points for every model; a machine drops out if its nameplate is out of range
        keep = np.all([np.isfinite(cop) for cop in cops.values()], axis=0)
        for name, cop in cops.items():
            rows.append(pd.DataFrame({"kind": m.kind, "machine": m.name, "model": name,
                                      "error": (true / cop - 1)[keep]}))
    return pd.concat(rows, ignore_index=True)


def summary(errors: pd.DataFrame, by: list[str]) -> pd.DataFrame:
    """Size of the errors over all points, and how many machines and points there were."""
    g = errors.assign(size=errors["error"].abs()).groupby(by, sort=False)
    return pd.DataFrame({
        "mean_error": g["error"].mean(), "median_size": g["size"].median(),
        "size_90_percent_stay_below": g["size"].quantile(0.9),
        "machines": g["machine"].nunique(), "points": g.size()})


def _loads(m: Machine) -> np.ndarray:
    return np.linspace(m.lowest, 1.0, 21)


def fit_standby(machines: list[Machine]) -> float:
    """Best straight part-load line through full load, least squares, machines weighted alike."""
    idle = np.concatenate([1 - _loads(m) for m in machines])
    above = np.concatenate([m.power_share(_loads(m)) - _loads(m) for m in machines])
    return float(idle @ above / (idle @ idle))


def part_load_errors(machines: list[Machine]) -> pd.DataFrame:
    """Error of the electricity at part load, each machine judged by a line fitted on the others."""
    rows = []
    for i, m in enumerate(machines):
        load, true = _loads(m), m.power_share(_loads(m))
        others = fit_standby(machines[:i] + machines[i + 1:])
        own = fit_standby([m])
        for name, standby in (("line fitted on the other machines", others),
                              ("line fitted on the machine itself", own),
                              ("electricity proportional to load", 0.0)):
            rows.append(pd.DataFrame({"kind": m.kind, "machine": m.name, "model": name,
                                      "load": load, "standby": standby,
                                      "error": (standby + (1 - standby) * load) / true - 1}))
    return pd.concat(rows, ignore_index=True)


def tank_losses(volumes_l=(200, 500, 1000, 2000), insulation=(0.05, 0.10, 0.15),
                difference_k: float = 45.0) -> pd.DataFrame:
    """Modelled standing loss at 45 K next to the highest one the EU allows, in W."""
    return pd.DataFrame(
        {"allowed_w": [float(standing_loss_limit_w(v)) for v in volumes_l],
         **{f"model_{1000 * s:.0f}_mm_w": [Tank(v / 1000, s).loss_w_per_k * difference_k
                                           for v in volumes_l] for s in insulation}},
        index=pd.Index(volumes_l, name="volume_l"))
