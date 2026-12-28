"""The site: its machines, what they cost to run, and one hour of its operation.

    cooling load   <- cold tank <- chiller (rejects its heat outdoors, or at 35 deg C to the
                                   heat pump)
    hot water load <- hot tank  <- heat pump, electric boiler, gas boiler
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .components import PartLoad, Tank, chiller_cop, heat_pump_cop

GLYCOL_KWH_PER_M3_K = 1.07              # from the dairy's own loads and flows


@dataclass(frozen=True)
class Site:
    # sizes, kW of cooling or heat
    chiller_kw: float = 220.0
    heat_pump_kw: float = 100.0
    electric_boiler_kw: float = 100.0
    gas_boiler_kw: float = 250.0
    hot_tank_m3: float = 10.0
    cold_tank_m3: float = 20.0
    # temperatures, deg C
    glycol_back: float = -1.2           # between the means of the two measured weeks
    glycol_spread: float = 2.0          # K between coming back and going out
    recovery: float = 35.0              # condenser water when the heat pump uses it
    hot_water: float = 65.0
    fresh_water: float = 10.0
    room: float = 20.0
    condenser_approach: float = 10.0    # K above outdoor air when the heat is rejected
    # efficiencies and costs
    chiller_line: PartLoad = PartLoad(0.09, 0.2)
    heat_pump_line: PartLoad = PartLoad(0.09, 0.2)
    electric_boiler: float = 0.99
    gas_boiler: float = 0.90            # heat per gas, gross calorific value
    surcharge: float = 60.0             # EUR/MWh on top of the day-ahead price
    gas_price: float = 86.0             # EUR/MWh, gross calorific value, CO2 price included
    gas_co2: float = 181.4              # g/kWh, gross calorific value
    start_cost: float = 1.0             # EUR per start of the heat pump
    limit_kw: float = np.inf            # electricity the load control allows per hour

    @property
    def hot_kwh(self) -> float:
        return (Tank(self.hot_tank_m3).capacity_kwh_per_k * (self.hot_water - self.fresh_water)
                if self.hot_tank_m3 else 0.0)

    @property
    def cold_kwh(self) -> float:
        return self.cold_tank_m3 * GLYCOL_KWH_PER_M3_K * self.glycol_spread

    @property
    def hot_loss(self) -> float:
        """Share of the stored heat lost per hour."""
        return (Tank(self.hot_tank_m3).loss_w_per_k * (self.hot_water - self.room) / 1000
                / self.hot_kwh if self.hot_tank_m3 else 0.0)

    @property
    def cold_loss(self) -> float:
        return (Tank(self.cold_tank_m3).loss_w_per_k
                * (self.room - self.glycol_back + self.glycol_spread) / 1000 / self.cold_kwh
                if self.cold_tank_m3 else 0.0)

    @property
    def heat_pump_full_kw(self) -> float:
        """Electricity of the heat pump at full load."""
        return self.heat_pump_kw / heat_pump_cop(self.recovery, self.hot_water)

    def heat_pump_power(self, heat: float) -> float:
        line = self.heat_pump_line
        return (self.heat_pump_full_kw * (line.standby + (1 - line.standby) * heat
                                          / self.heat_pump_kw) if heat > 0 else 0.0)

    def heat_from(self, waste: float) -> float:
        """Most heat the heat pump can make from this much waste heat; 0 below its lowest load."""
        full, line = self.heat_pump_full_kw, self.heat_pump_line
        heat = ((waste + line.standby * full)
                / (1 - (1 - line.standby) * full / self.heat_pump_kw))
        heat = min(heat, self.heat_pump_kw)
        return heat if heat >= line.lowest * self.heat_pump_kw - 1e-9 else 0.0

    def chiller_full_kw(self, outdoor) -> tuple[np.ndarray, np.ndarray]:
        """Electricity of the chiller at full load: heat kept for the heat pump, or rejected."""
        outdoor = np.asarray(outdoor, float) + self.condenser_approach
        kept = chiller_cop(self.glycol_back, np.maximum(outdoor, self.recovery))
        rejected = chiller_cop(self.glycol_back, np.maximum(outdoor, 25.0))
        return self.chiller_kw / kept, self.chiller_kw / rejected

    def chiller_power(self, kept: float, rejected: float, full: tuple[float, float]) -> float:
        """Electricity for cooling in both modes. Below its lowest load the machine cycles."""
        cooling, line = kept + rejected, self.chiller_line
        if cooling <= 0:
            return 0.0
        load = max(cooling / self.chiller_kw, line.lowest)
        per_kw = (line.standby + (1 - line.standby) * load) / (load * self.chiller_kw)
        return per_kw * (kept * full[0] + rejected * full[1])

    def cooling_within(self, limit: float, full: float) -> float:
        """Most cooling the chiller makes with this much electricity; `full` at full load."""
        line = self.chiller_line
        at_lowest = full * (line.standby + (1 - line.standby) * line.lowest)
        if limit < at_lowest:                               # it cycles at its lowest load
            return line.lowest * self.chiller_kw * limit / at_lowest
        return min((limit / full - line.standby) / (1 - line.standby), 1.0) * self.chiller_kw


@dataclass
class State:
    hot: float                          # kWh in the tanks
    cold: float
    running: bool = False               # heat pump, in the hour before


@dataclass(frozen=True)
class Orders:
    """What a controller asks for in one hour, in kW. `chiller=None`: just follow the load.

    `cold_floor` is a level of the cold tank in kWh. The chiller makes more than it was asked for
    if the real load would otherwise take the tank below it.
    Nobody orders gas: the boiler starts within minutes, so it runs only once the tank is empty.
    """
    heat_pump: float = 0.0
    electric: float = 0.0
    chiller: float | None = None
    cold_floor: float = 0.0


def operate(site: Site, state: State, orders: Orders, cooling: float, hot: float,
            full: tuple[float, float]) -> tuple[State, dict[str, float]]:
    """One hour with the real loads. The machines' own controls keep the tanks within limits.

    Cooling has priority: the chiller makes up what the cold tank lacks. The heat pump gets no
    more than the chiller's waste heat. The gas boiler makes up what the hot tank lacks.

    Above `limit_kw` the load control first stops the electric boiler, then turns down the heat
    pump, and lets the cold tank help the chiller. Cooling that is still missing is made anyway.
    """
    stored = state.cold * (1 - site.cold_loss)
    if orders.chiller is None:
        wanted = cooling + site.cold_kwh * site.cold_loss
        wanted += 0.0 if stored >= site.cold_kwh / 2 else min(site.cold_kwh / 2 - stored, 20.0)
    else:
        wanted = max(orders.chiller, cooling - stored + orders.cold_floor)
    made = float(np.clip(wanted, max(cooling - stored, 0.0),
                         max(cooling - stored + site.cold_kwh, 0.0)))
    made = min(made, site.chiller_kw)
    if site.chiller_power(0.0, made, full) > site.limit_kw:
        made = min(made, max(cooling - stored, site.cooling_within(site.limit_kw, full[1])))
    cold = stored + made - cooling
    warm = max(-cold, 0.0)
    cold = max(cold, 0.0)

    # the chiller keeps just the heat that the heat pump takes, and rejects the rest outdoors
    waste_per_kw = 1 + site.chiller_power(made, 0.0, full) / made if made else 1.0
    lowest = site.heat_pump_line.lowest * site.heat_pump_kw
    heat = min(orders.heat_pump, site.heat_from(made * waste_per_kw))
    heat = heat if heat >= lowest - 1e-6 else 0.0

    level = state.hot * (1 - site.hot_loss)
    room = site.hot_kwh - level + hot                       # heat that fits in this hour
    electric = min(orders.electric, max(room - heat, 0.0))
    if heat > room + 1e-9:
        heat = room if room >= lowest else 0.0

    def power(heat: float) -> float:
        """Electricity of chiller and heat pump together."""
        kept = min((heat - site.heat_pump_power(heat)) / waste_per_kw, made)
        return site.chiller_power(kept, made - kept, full) + site.heat_pump_power(heat)

    if heat > 0 and power(heat) > site.limit_kw:            # a straight line above `lowest`
        least, most = power(lowest), power(heat)
        heat = lowest + (site.limit_kw - least) / (most - least) * (heat - lowest) \
            if least <= site.limit_kw else 0.0
    electric = min(electric, max(site.limit_kw - power(heat), 0.0) * site.electric_boiler)
    gas = min(max(hot - level - heat - electric, 0.0), site.gas_boiler_kw)
    level += heat + electric + gas - hot
    short = max(-level, 0.0)
    electricity = power(heat) + electric / site.electric_boiler
    start = heat > 0 and not state.running
    return State(max(level, 0.0), cold, heat > 0), {
        "electricity": electricity, "gas": gas / site.gas_boiler, "start": float(start),
        "chiller": made, "heat_pump": heat, "electric": electric, "gas_heat": gas,
        "warm": warm, "short": short, "hot_level": max(level, 0.0), "cold_level": cold}


def bill(site: Site, log: pd.DataFrame, year: pd.DataFrame) -> pd.DataFrame:
    """EUR and kg of CO2 per hour."""
    tariff = year["spot"] + site.surcharge
    return pd.DataFrame({
        "electricity_eur": log["electricity"] * tariff / 1000,
        "gas_eur": log["gas"] * site.gas_price / 1000,
        "starts_eur": log["start"] * site.start_cost,
        "co2_kg": (log["electricity"] * year["co2_g"] + log["gas"] * site.gas_co2) / 1000,
    }, index=year.index)
