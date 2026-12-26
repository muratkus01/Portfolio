"""Energy sharing under section 42c EnWG: conditions, quarter-hour allocation, balancing groups.

Three separate questions, three functions:

    check_project           does the arrangement meet the conditions of section 42c EnWG?
    allocate_quarter_hours  who receives which kWh in which quarter-hour?
    balance_by_group        which balancing group answers for which kWh?

`RULES` quotes no law. It paraphrases each rule in one line and names the provision and the
page it was read on (2026-12-26). This is a model, not legal advice.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date

import numpy as np

ENWG_42C = "https://www.gesetze-im-internet.de/enwg_2005/__42c.html"
ENWG_20 = "https://www.gesetze-im-internet.de/enwg_2005/__20.html"
NOTICE_73 = ("https://www.bundesnetzagentur.de/DE/Beschlusskammern/BK06/BK6_81_GPKE_GeLi/"
             "Mitteilung_Nr_73/MitteilungNr73.html")
FAQ_SHARING = "https://www.bundesnetzagentur.de/DE/Vportal/Energie/Energy_Sharing/start.html"
FAQ_SOLAR = ("https://www.bundesnetzagentur.de/DE/Fachthemen/ElektrizitaetundGas/"
             "ErneuerbareEnergien/Solaranlagen/start.html")

SAME_AREA_FROM = date(2026, 6, 1)
ADJACENT_AREA_FROM = date(2028, 6, 1)
QUARTER_HOURLY = ("zsg", "rlm")      # Zaehlerstandsgangmessung, registrierende Leistungsmessung
OPERATORS = ("natural_person", "partnership", "private_legal_entity")


@dataclass(frozen=True)
class Rule:
    text: str
    provision: str
    url: str


RULES = {
    "renewable": Rule("the plant is renewable, or a storage that holds only renewable electricity",
                      "s. 42c (1) sentence 1 EnWG", ENWG_42C),
    "operator": Rule("the operator is a natural person, or a partnership or private legal entity "
                     "whose members are all final customers or public legal entities",
                     "s. 42c (1) no. 1 EnWG", ENWG_42C),
    "supply_contract": Rule("a supply contract exists between operator and consumer",
                            "s. 42c (1) no. 2 EnWG", ENWG_42C),
    "sharing_contract": Rule("a sharing contract fixes scope of use, allocation key and price",
                             "s. 42c (1) no. 3 and (3) EnWG", ENWG_42C),
    "area": Rule("plant and consumers lie in one distribution balancing area; from 1 June 2028 "
                 "also in a directly adjacent one in the same control zone",
                 "s. 42c (1) no. 4 and (4) EnWG", ENWG_42C),
    "not_commercial": Rule("operating the plant is not mainly a commercial or self-employed "
                           "activity", "s. 42c (1) no. 5 EnWG", ENWG_42C),
    "metering_consumer": Rule("the consumer's draw is metered per quarter-hour",
                              "s. 42c (1) no. 6 EnWG", ENWG_42C),
    "metering_plant": Rule("the plant's output is metered per quarter-hour",
                           "s. 42c (1) no. 7 EnWG", ENWG_42C),
    "company_size": Rule("a company takes part only if it is micro, small or medium-sized",
                         "s. 42c (2) EnWG", ENWG_42C),
    "information": Rule("the operator informs the consumer in text form, before the contract, "
                        "that the plant does not cover all demand",
                        "s. 42c (6) sentence 2 EnWG", ENWG_42C),
    "residual_supply": Rule("the consumer freely chooses the supplier of the remaining demand",
                            "s. 42c (6) sentence 3 EnWG", ENWG_42C),
    "balancing_group": Rule("every feed-in and draw point belongs to a balancing group",
                            "s. 20 (1a) EnWG; notice no. 73", NOTICE_73),
    "direct_marketing": Rule("the plant is in direct marketing; the fixed feed-in tariff is "
                             "excluded", "s. 21 (2) no. 1 EEG; regulator's FAQ", FAQ_SOLAR),
}


@dataclass(frozen=True)
class Plant:
    kwp: float
    renewable: bool = True
    operator: str = "partnership"
    operator_members_eligible: bool = True   # all final customers or public legal entities
    mainly_commercial: bool = False
    balancing_area: str = "DSO-A"
    control_zone: str = "TSO-1"
    metering: str = "zsg"
    marketing: str = "direct"                # direct | feed_in_tariff
    balancing_group: str | None = "service-provider"


@dataclass(frozen=True)
class Consumer:
    name: str
    company: bool = False
    sme: bool = True                         # read only if `company`
    balancing_area: str = "DSO-A"
    control_zone: str = "TSO-1"
    metering: str = "zsg"                    # slp | zsg | rlm
    supply_contract: bool = True
    key: float | str | None = "consumption"  # a fixed share, or the name of a written rule
    price_ct_kwh: float | None = 8.0         # 0 means free of charge, None means not agreed
    informed: bool = True
    free_residual_supplier: bool = True
    balancing_group: str | None = "service-provider"


@dataclass(frozen=True)
class Project:
    plant: Plant
    consumers: tuple[Consumer, ...]
    adjacent_areas: frozenset[frozenset[str]] = field(default_factory=frozenset)


@dataclass(frozen=True)
class Finding:
    rule: str
    who: str

    def __str__(self) -> str:
        r = RULES[self.rule]
        return f"{self.who}: not met: {r.text} ({r.provision})"


def _area_ok(plant: Plant, c: Consumer, adjacent, on: date) -> bool:
    if c.balancing_area == plant.balancing_area:
        return on >= SAME_AREA_FROM
    return (on >= ADJACENT_AREA_FROM and c.control_zone == plant.control_zone
            and frozenset((c.balancing_area, plant.balancing_area)) in adjacent)


def check_project(project: Project, on: date) -> list[Finding]:
    """Every condition the project does not meet on the given day. Empty means none found."""
    p = project.plant
    plant_checks = {
        "renewable": p.renewable,
        "operator": p.operator in OPERATORS and (p.operator == "natural_person"
                                                 or p.operator_members_eligible),
        "not_commercial": not p.mainly_commercial,
        "metering_plant": p.metering in QUARTER_HOURLY,
        "direct_marketing": p.marketing == "direct",
        "balancing_group": p.balancing_group is not None,
    }
    out = [Finding(rule, "plant") for rule, ok in plant_checks.items() if not ok]
    for c in project.consumers:
        checks = {
            "supply_contract": c.supply_contract,
            "sharing_contract": c.key is not None and c.price_ct_kwh is not None,
            "area": _area_ok(p, c, project.adjacent_areas, on),
            "metering_consumer": c.metering in QUARTER_HOURLY,
            "company_size": not c.company or c.sme,
            "information": c.informed,
            "residual_supply": c.free_residual_supplier,
            "balancing_group": c.balancing_group is not None,
        }
        out += [Finding(rule, c.name) for rule, ok in checks.items() if not ok]
    return out


def supplier_duties_waived(kwp: float, household_operator: bool,
                           same_multi_party_building: bool = False) -> bool:
    """Do sections 5 and 40 to 42 EnWG fall away? Section 42c (7) EnWG.

    Yes up to 30 kW for a household's plant, and up to 100 kW for a plant run by households
    living in the same multi-party building.
    """
    if not household_operator:
        return False
    return kwp <= (100.0 if same_multi_party_building else 30.0)


# --------------------------------------------------------------------- allocation
@dataclass(frozen=True)
class Allocation:
    """All quantities in kWh per quarter-hour."""
    shared: np.ndarray      # (T, n) delivered by the plant operator
    residual: np.ndarray    # (T, n) delivered by the consumer's other supplier
    surplus: np.ndarray     # (T,)   fed in but not shared, sold elsewhere


def consumption_keys(draw_kwh: np.ndarray) -> np.ndarray:
    """The written rule "in proportion to consumption in the same quarter-hour"."""
    tot = draw_kwh.sum(axis=1, keepdims=True)
    return np.divide(draw_kwh, tot, out=np.zeros_like(draw_kwh, dtype=float), where=tot > 0)


def allocate_quarter_hours(feed_in_kwh: np.ndarray, draw_kwh: np.ndarray,
                           keys: np.ndarray) -> Allocation:
    """Each consumer gets its share of the simultaneous feed-in, capped at its own draw.

        shared[t, i] = min(key[t, i] * feed_in[t], draw[t, i])

    `keys` has shape (n,) for a fixed key or (T, n) for one that changes per quarter-hour.
    What a consumer cannot use is not passed on to the others, because the key says who may
    use what; it becomes surplus and is sold elsewhere. Nothing carries over between
    quarter-hours. The statute asks for a key without prescribing its form.
    """
    g = np.asarray(feed_in_kwh, dtype=float)
    d = np.asarray(draw_kwh, dtype=float)
    if d.ndim != 2 or g.shape != (d.shape[0],):
        raise ValueError(f"feed-in {g.shape} does not match draw {d.shape}")
    if not (np.isfinite(g).all() and np.isfinite(d).all()) or (g < 0).any() or (d < 0).any():
        raise ValueError("metered quantities must be finite and not negative")
    k = np.asarray(keys, dtype=float)
    if k.shape not in ((d.shape[1],), d.shape):
        raise ValueError(f"keys {k.shape} do not match draw {d.shape}")
    k = np.broadcast_to(k, d.shape)
    if not np.isfinite(k).all() or (k < 0).any() or (k.sum(axis=1) > 1 + 1e-9).any():
        raise ValueError("keys must be shares that are not negative and add up to at most 1")
    shared = np.minimum(k * g[:, None], d)
    return Allocation(shared=shared, residual=d - shared,
                      surplus=np.maximum(g - shared.sum(axis=1), 0.0))


# --------------------------------------------------------------------- balancing groups
def balance_by_group(project: Project, a: Allocation) -> dict[str, dict[str, np.ndarray]]:
    """Per balancing group and quarter-hour: metered feed-in and draw, transfers, open position.

    Every metering point is booked in full in exactly one group. If a consumer sits in another
    group than the plant, the shared energy moves between the two groups as a transfer. The
    transfer is this model's reading of how a second supplier fits in; the regulator's notice
    describes the case in which one service provider holds both sides, where it is zero.

    `position` > 0 means the group has energy left to sell, < 0 that it has to buy.
    """
    p = project.plant
    if p.balancing_group is None or any(c.balancing_group is None for c in project.consumers):
        raise ValueError("every metering point needs a balancing group")
    if a.shared.shape[1] != len(project.consumers):
        raise ValueError("one allocation column per consumer expected")
    T = len(a.surplus)
    groups = {name: {k: np.zeros(T) for k in ("feed_in", "draw", "transfer")}
              for name in dict.fromkeys((p.balancing_group,
                                         *(c.balancing_group for c in project.consumers)))}
    groups[p.balancing_group]["feed_in"] += a.surplus + a.shared.sum(axis=1)
    for i, c in enumerate(project.consumers):
        groups[c.balancing_group]["draw"] += a.shared[:, i] + a.residual[:, i]
        if c.balancing_group != p.balancing_group:
            groups[p.balancing_group]["transfer"] -= a.shared[:, i]
            groups[c.balancing_group]["transfer"] += a.shared[:, i]
    for g in groups.values():
        g["position"] = g["feed_in"] - g["draw"] + g["transfer"]
    return groups


def project_for(members, kwp: float, price_ct_kwh: float, second_supplier: int = 0) -> Project:
    """The model community as a section 42c project, `second_supplier` members with their own
    supplier for the remaining demand and therefore in another balancing group."""
    return Project(
        plant=Plant(kwp=kwp),
        consumers=tuple(Consumer(name=m.name, company=m.profile == "commercial",
                                 price_ct_kwh=price_ct_kwh,
                                 balancing_group=("other-supplier" if i < second_supplier
                                                  else "service-provider"))
                        for i, m in enumerate(members)))
