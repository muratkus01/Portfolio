"""Configuration for the energy-community problem.

The project's premise is that the **allocation rule is not neutral**: how shared generation is
attributed to members determines each member's price signal, which determines their behaviour,
which would change the community's physical operation once members respond to it (they do not
respond in this model). The legal route is a set of switches. Energy sharing across the public
grid follows section 42c EnWG; its conditions and sources are in `para42c.py`.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace


@dataclass(frozen=True)
class MemberConfig:
    """One community member."""
    name: str
    annual_kwh: float                 # inflexible demand
    profile: str = "household"        # household | commercial
    pv_kwp: float = 0.0               # individually owned PV
    battery_kwh: float = 0.0
    battery_kw: float = 0.0
    has_heat_pump: bool = False
    has_ev: bool = False
    share_key: float = 1.0            # ownership share of the community assets


@dataclass(frozen=True)
class CommunityConfig:
    """Community physical assets and grid connection limits.

    Note on planned community storage extensions:
    The following parameters are declared for planned community storage extensions
    and are not yet read by current sharing allocation clearing models:
    - shared_battery_kwh: centralized community battery capacity (kWh)
    - shared_battery_kw: centralized community battery peak power (kW)
    - eta_c: battery charging efficiency
    - eta_d: battery discharging efficiency
    """
    shared_pv_kwp: float = 120.0
    shared_battery_kwh: float = 100.0  # declared for planned community storage extension
    shared_battery_kw: float = 50.0    # declared for planned community storage extension
    eta_c: float = 0.95                # declared for planned community storage extension
    eta_d: float = 0.95                # declared for planned community storage extension
    feeder_limit_kw: float = 250.0     # LV feeder thermal limit at transformer (local DSO code)


@dataclass(frozen=True)
class RegimeConfig:
    """The legal route, as a set of switches.

    Statutory figures carry their provision. Everything else (retail price parts, internal
    prices) is a model assumption.
    """
    name: str = "para_42b"            # individual | mieterstrom | para_42b | para_42c

    # what a member pays for a kWh received from within the community
    shared_network_charge: float = 0.0     # EUR/kWh; 0 under building-level supply
    shared_levies: float = 0.0
    shared_electricity_tax: float = 0.0
    shared_vat: float = 0.19

    # residual supply from the grid (assumed retail price build-up)
    grid_energy: float = 0.090
    grid_margin: float = 0.030
    grid_network_charge: float = 0.085
    grid_levies: float = 0.015
    grid_electricity_tax: float = 0.02050  # EUR/kWh (§ 3 StromStG)
    grid_vat: float = 0.19                 # 19% standard VAT (UStG § 12(1))

    # export of surplus community generation
    # 7.86 ct/kWh is the rate for building PV up to 10 kW, partial feed-in, commissioned August
    # 2025 to January 2026 (§ 48 (2), § 53 (1) EEG). Generous for the 120 kWp model plant, which
    # as a single plant above 100 kW could not claim it at all (§ 21 (1) no. 1 EEG).
    feed_in_tariff: float = 0.0786
    # In direct marketing a kWh is worth the market value instead. 4.508 ct/kWh is the annual
    # market value of solar for 2025 (netztransparenz.de). A market premium comes on top of
    # every kWh fed in, shared or not, so it cancels when sharing is compared with selling.
    direct_marketing: bool = False
    market_value: float = 0.04508
    mieterstrom_surcharge: float = 0.0     # EUR/kWh (§ 21 (3), § 48a EEG)

    # internal price for shared energy, EUR/kWh, before the charges above
    internal_price: float = 0.20

    def __post_init__(self) -> None:
        if self.name not in {"individual", "mieterstrom", "para_42b", "para_42c"}:
            raise ValueError(f"unknown regime {self.name!r}")


REGIMES = {
    # Every member supplied separately; PV self-consumption only behind their own meter.
    "individual": RegimeConfig(name="individual", internal_price=0.0),
    # § 21 (3) EEG: supply in the building or quarter without using the grid, surcharge payable.
    # 2.61 ct/kWh is close to the rate up to 10 kW from August 2024 to January 2025 (2.616).
    "mieterstrom": RegimeConfig(name="mieterstrom", mieterstrom_surcharge=0.0261,
                                shared_electricity_tax=0.02050, internal_price=0.24),
    # § 42b EnWG: sharing inside one building, without using the grid.
    "para_42b": RegimeConfig(name="para_42b", internal_price=0.20),
    # § 42c EnWG: sharing over the public distribution grid. Shared energy pays the same network
    # charge and levies as any other supply, and the plant must be in direct marketing
    # (sources in para42c.py). The internal price of 8 ct/kWh is an assumption near the middle
    # of the range in which both sides gain (community.internal_price_window).
    "para_42c": RegimeConfig(name="para_42c", shared_network_charge=0.085,
                             shared_levies=0.015, shared_electricity_tax=0.02050,
                             direct_marketing=True, internal_price=0.08),
}


@dataclass(frozen=True)
class RunConfig:
    """Run configuration for REC simulations.

    `obedient_members` is read nowhere: members do not respond to prices in this model.
    """
    dt: float = 0.25
    days: int = 14
    seed: int = 0
    mechanism: str = "dynamic_proportional"
    # static_key | dynamic_proportional | optimisation | market
    obedient_members: bool = True
    correlation: float = 0.35         # inter-member load correlation - see below

    community: CommunityConfig = field(default_factory=CommunityConfig)
    regime: RegimeConfig = field(default_factory=lambda: REGIMES["para_42b"])
    members: tuple[MemberConfig, ...] = ()

    @property
    def steps_per_day(self) -> int:
        return int(round(24.0 / self.dt))

    def with_(self, **kwargs) -> "RunConfig":
        return replace(self, **kwargs)


def default_members(n: int = 20, seed: int = 0) -> tuple[MemberConfig, ...]:
    """A mixed community: mostly households, a few commercial, varied flexibility.

    Heterogeneity is the point. A community of identical members has nothing to share - the
    value comes entirely from *complementarity* between profiles, which is why the load
    correlation parameter matters more than any other modelling choice here.
    """
    import numpy as np
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        commercial = i % 7 == 0
        out.append(MemberConfig(
            name=f"{'com' if commercial else 'hh'}{i:02d}",
            annual_kwh=float(rng.uniform(8000, 25000) if commercial
                             else rng.uniform(1800, 5200)),
            profile="commercial" if commercial else "household",
            pv_kwp=float(rng.choice([0.0, 0.0, 5.0, 8.0])),
            battery_kwh=float(rng.choice([0.0, 0.0, 0.0, 8.0])),
            battery_kw=5.0,
            has_heat_pump=bool(rng.random() < 0.35),
            has_ev=bool(rng.random() < 0.4),
            share_key=1.0,
        ))
    return tuple(out)
