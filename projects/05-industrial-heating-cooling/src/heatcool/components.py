"""Models of the supply: heat pump, chiller, free cooling and storage tank.

All of them give, for known temperatures, electricity or losses that are linear in the heat
moved. That is what a mixed-integer programme needs: temperatures are data, heat is decided.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

KELVIN = 273.15
WATER_KWH_PER_M3_K = 4.186 * 998 / 3600

# Jesper et al. (2021), Table 5, equation 4-6.2: heat pumps of 50 kW and more with HFC or HFO
A, B, C = 1.4480e12, 88.730, -4.9460
SIGMA = 0.28                                    # standard deviation of the COP
SOURCE_IN = (-10.0, 60.0)                       # deg C, range of validity
SINK_OUT = (25.0, 100.0)
LIFT = (10.0, 78.0)                             # K


def heat_pump_cop(source_in, sink_out, strict: bool = True):
    """Heat delivered per electricity at full load.

    The lift is the sink's outlet minus the source's inlet temperature, as in the paper. Outside
    the paper's range of validity this raises, or gives NaN with strict=False.
    """
    source_in, sink_out = np.asarray(source_in, float), np.asarray(sink_out, float)
    lift = sink_out - source_in
    valid = ((source_in >= SOURCE_IN[0]) & (source_in < SOURCE_IN[1])
             & (sink_out >= SINK_OUT[0]) & (sink_out < SINK_OUT[1])
             & (lift >= LIFT[0]) & (lift <= LIFT[1]))
    if strict and not np.all(valid):
        raise ValueError("temperatures outside the range the regression was fitted on")
    cop = A * (np.where(valid, lift, np.nan) + 2 * B) ** C
    return cop if cop.ndim else float(cop)


def chiller_cop(water_in, condenser_out, strict: bool = True):
    """Cooling per electricity at full load: a chiller is a heat pump whose cold side is used."""
    return heat_pump_cop(water_in, condenser_out, strict) - 1


@dataclass(frozen=True)
class PartLoad:
    """Power at part load as a straight line: `standby` of full power plus the rest by load."""
    standby: float = 0.0                        # share of full power at a load of zero
    lowest: float = 0.2                         # smallest load the machine runs at

    def power(self, load, full_power=1.0):
        """Electricity at a load between `lowest` and 1; zero when the machine is off."""
        load = np.asarray(load, float)
        if np.any((load != 0) & (load < self.lowest - 1e-9)) or np.any(load > 1 + 1e-9):
            raise ValueError("load outside the machine's range")
        return np.where(load > 0, full_power * (self.standby + (1 - self.standby) * load), 0.0)


def free_cooling_share(outdoor, supply: float, back: float, approach: float = 5.0):
    """Share of the cooling a dry cooler can do without the compressor.

    It cools the returning water down to the outdoor temperature plus `approach`. No measured
    curve stands behind this; the approach is an assumption.
    """
    if back <= supply:
        raise ValueError("the water has to come back warmer than it was supplied")
    reached = np.asarray(outdoor, float) + approach
    return np.clip((back - reached) / (back - supply), 0.0, 1.0)


@dataclass(frozen=True)
class Tank:
    """Upright cylinder, fully mixed for its losses."""
    volume_m3: float
    insulation_m: float = 0.10
    conductivity: float = 0.04                  # W/(m K), mineral wool or foam
    surface: float = 8.0                        # W/(m2 K), from the outside to the room
    slenderness: float = 2.0                    # height over diameter

    @property
    def area_m2(self) -> float:
        diameter = (4 * self.volume_m3 / (np.pi * self.slenderness)) ** (1 / 3)
        return np.pi * diameter ** 2 * (0.5 + self.slenderness)

    @property
    def loss_w_per_k(self) -> float:
        return self.area_m2 / (self.insulation_m / self.conductivity + 1 / self.surface)

    @property
    def capacity_kwh_per_k(self) -> float:
        return self.volume_m3 * WATER_KWH_PER_M3_K

    def decay_per_hour(self) -> float:
        """Share of the heat above room temperature that is lost in an hour."""
        return 1 - np.exp(-self.loss_w_per_k / 1000 / self.capacity_kwh_per_k)


def standing_loss_limit_w(volume_l):
    """Highest standing loss the EU allows a hot water tank of up to 2,000 l.

    Regulation (EU) 814/2013, Annex II, 2.1, in W. The energy label compares losses at 45 K
    between store and room.
    """
    volume_l = np.asarray(volume_l, float)
    if np.any(volume_l > 2000):
        raise ValueError("the regulation covers tanks up to 2,000 l")
    return 16.66 + 8.33 * volume_l ** 0.4
