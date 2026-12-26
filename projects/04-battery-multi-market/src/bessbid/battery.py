"""A price-taking battery that sells fixed hourly volumes in the day-ahead auction.

The plan for a delivery day is a small MILP. The battery starts and ends each day empty, for
every forecast and for perfect foresight alike, so a day's result depends on that day's
forecast and not on what an earlier one left in storage.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import diags, eye, hstack


@dataclass(frozen=True)
class Battery:
    """Rating and losses; the losses, limits and wear cost are Project 02's."""
    power_mw: float = 10.0
    energy_mwh: float = 20.0
    soc_min_frac: float = 0.05
    soc_max_frac: float = 0.95
    eta_c: float = 0.95
    eta_d: float = 0.95
    wear_eur_mwh: float = 3.0        # per MWh charged and per MWh discharged

    @property
    def usable_mwh(self) -> float:
        """Energy between the two state-of-charge limits, MWh in storage."""
        return self.energy_mwh * (self.soc_max_frac - self.soc_min_frac)

    @property
    def burn_price(self) -> float:
        """Price in EUR/MWh below which charging and discharging in the same hour would pay.

        Replacing 1 MWh charged and eta_c * eta_d MWh discharged by nothing leaves the storage
        level as it was and changes the net revenue by p (1 - e) + wear (1 + e), e = eta_c eta_d.
        """
        e = self.eta_c * self.eta_d
        if e == 1.0:
            return -float("inf")                         # no losses to burn energy with
        return -self.wear_eur_mwh * (1 + e) / (1 - e)


@dataclass(frozen=True)
class Limits:
    """What a day's schedule must stay within, one value per step where an array.

    charge_max, discharge_max: MW. level_min, level_max: energy above the battery's lower limit
    at the end of the step, MWh. start: that energy at the start and at the end of the day.
    """
    charge_max: np.ndarray
    discharge_max: np.ndarray
    level_min: np.ndarray
    level_max: np.ndarray
    start: float = 0.0

    @property
    def idle(self) -> bool:
        """Whether a battery that trades nothing all day stays within the limits."""
        return bool((self.level_min <= self.start + 1e-9).all()
                    and (self.level_max >= self.start - 1e-9).all())


def step_hours(steps_per_day: int) -> float:
    """Length in hours of one step of a delivery day: 23 to 25 hours or 92 to 100 quarters."""
    if 23 <= steps_per_day <= 25:
        return 1.0
    if 92 <= steps_per_day <= 100:
        return 0.25
    raise ValueError(f"{steps_per_day} steps are neither a day of hours nor of quarter-hours")


def plan(price: np.ndarray, bat: Battery, binary: bool = True, dt: float = 1.0,
         limits: Limits | None = None) -> tuple[np.ndarray, np.ndarray]:
    """Charge and discharge power (MW, constant over each step) that maximises net revenue.

    price: EUR/MWh per step of the horizon, the planner's forecast. dt: hours per step.
    binary: forbid charging and discharging in the same step. Without it the problem is a
        linear relaxation, which at negative prices burns energy through the losses, so its
        value is an upper bound and not a schedule.
    The binaries are left out where every price lies above `burn_price`: both at once never
    pays there, so the relaxation's optimum is already a schedule.
    limits: what else the schedule must stay within, e.g. what sold reserve leaves free.
    Without them the battery starts empty (at its lower limit) and ends empty.
    Raises RuntimeError if the solver does not prove optimality.
    """
    price = np.asarray(price, float)
    n, p = len(price), bat.power_mw
    binary = binary and price.min() <= bat.burn_price
    # variables per hour: charge, discharge, energy above the lower limit, charging allowed
    cost = dt * np.concatenate([price + bat.wear_eur_mwh, -(price - bat.wear_eur_mwh),
                                np.zeros(2 * n)])
    unit, before = eye(n), diags([1.0], [-1], shape=(n, n))
    balance = hstack([-dt * bat.eta_c * unit, dt * unit / bat.eta_d,
                      unit - before, 0 * unit]).tocsr()
    charging = hstack([unit, 0 * unit, 0 * unit, -p * unit]).tocsr()
    discharging = hstack([0 * unit, unit, 0 * unit, p * unit]).tocsr()
    level, lowest = np.full(n, bat.usable_mwh), np.zeros(4 * n)
    power, begin = np.full(2 * n, p), np.zeros(n)
    level[-1] = 0.0                                      # empty at the end
    if limits is not None:
        power = np.concatenate([limits.charge_max, limits.discharge_max])
        level, begin[0] = np.array(limits.level_max, float), limits.start
        lowest[2 * n:3 * n] = limits.level_min
        level[-1] = lowest[3 * n - 1] = limits.start
    res = milp(cost,
               constraints=[LinearConstraint(balance, begin, begin),
                            LinearConstraint(charging, -np.inf, 0.0),
                            LinearConstraint(discharging, -np.inf, p)],
               bounds=Bounds(lowest, np.concatenate([power, level, np.ones(n)])),
               integrality=np.repeat([0, 0, 0, int(binary)], n),
               options={"mip_rel_gap": 1e-9})
    if res.status != 0:
        raise RuntimeError(f"battery plan not solved to optimality: {res.message}")
    return res.x[:n], res.x[n:2 * n]


def settle(charge: np.ndarray, discharge: np.ndarray, price: np.ndarray, bat: Battery,
           dt: float = 1.0) -> float:
    """Net revenue in EUR of a schedule in MW at the realised price, after wear."""
    charge, discharge, price = (np.asarray(a, float) for a in (charge, discharge, price))
    return float(dt * (np.sum(price * (discharge - charge))
                       - bat.wear_eur_mwh * np.sum(charge + discharge)))


def state_of_charge(charge: np.ndarray, discharge: np.ndarray, bat: Battery,
                    dt: float = 1.0) -> np.ndarray:
    """Energy in storage after each step, MWh, for a day that starts at the lower limit."""
    moved = bat.eta_c * np.asarray(charge, float) - np.asarray(discharge, float) / bat.eta_d
    return bat.energy_mwh * bat.soc_min_frac + np.cumsum(dt * moved)
