"""Measured cooling and heating loads of a dairy: one winter and one summer week (CC BY 4.0).

The files call every flow a mass flow in kg/s. Their own loads contradict that, see `UNITS`:
the glycol flow is in m3/h and the hot-water flow in kg/h. Columns are named accordingly here.
"""
from __future__ import annotations

import hashlib
import json
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

RECORD = "https://zenodo.org/api/records/10497515"
RAW = Path(__file__).resolve().parents[2] / "data/raw/zenodo_10497515"
FILES = {
    "winter": ("03_Figure_2_Cooling load in winter week 10.csv",
               "05_Figure_6_Heat load in winter week 10.csv"),
    "summer": ("04_Figure_3_Cooling load in summer week 25.csv",
               "06_Figure_7_Heat load in summer week 25.csv"),
}
WEEKS = tuple(FILES)


@dataclass(frozen=True)
class Circuit:
    """One glycol circuit: its flow and both temperatures were measured."""
    flow: str        # m3/h
    warm: str        # deg C, coming back from the consumers
    cold: str        # deg C, going to them
    load: str        # kW of cooling, as given in the file


# the file calls the flow to the consumers `tur` in one circuit and `retur` in the other
CIRCUITS = {
    "process cooling": Circuit("process_m3h", "process_warm_c", "process_cold_c", "process_kw"),
    "air conditioning and cold rooms": Circuit("rooms_m3h", "rooms_warm_c", "rooms_cold_c",
                                               "rooms_kw"),
}
# Hot water: only the flow was measured, the load follows from two assumed temperatures.
HOT_WATER = {
    "cleaning in place": ("cip_kgh", "cip_kw"),
    "truck hall": ("truck_hall_kgh", "truck_hall_kw"),
    "process hot water": ("process_water_kgh", "process_water_kw"),
    "surplus": ("surplus_kgh", "surplus_kw"),
}
NAMES = {
    "mdot_HX": "process_m3h", "t_tur_HX": "process_cold_c", "t_retur_HX": "process_warm_c",
    "Qdot_from_mdot_HX": "process_kw",
    "mdot_AC": "rooms_m3h", "t_tur_AC": "rooms_warm_c", "t_retur_AC": "rooms_cold_c",
    "Qdot_from_mdot_AC": "rooms_kw",
    "mdot_CIP": "cip_kgh", "Qdot_from_mdot_CIP": "cip_kw",
    "mdot_tank": "truck_hall_kgh", "Qdot_from_mdot_tank": "truck_hall_kw",
    "mdot_pro": "process_water_kgh", "Qdot_from_mdot_pro": "process_water_kw",
    "mdot_drain": "surplus_kgh", "Qdot_from_mdot_drain": "surplus_kw",
}


def download(folder: Path = RAW) -> None:
    """Fetch the record's tables that are not in the folder yet and check their MD5 sums."""
    wanted = {name for pair in FILES.values() for name in pair}
    if all((folder / name).exists() for name in wanted):
        return
    folder.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(RECORD, timeout=60) as answer:
        listed = {f["key"]: f for f in json.load(answer)["files"]}
    for name in sorted(wanted):
        if (folder / name).exists():
            continue
        url = f"{RECORD}/files/{urllib.parse.quote(name)}/content"
        with urllib.request.urlopen(url, timeout=120) as answer:
            content = answer.read()
        if "md5:" + hashlib.md5(content).hexdigest() != listed[name]["checksum"]:
            raise ValueError(f"{name}: the MD5 sum differs from the one Zenodo lists")
        (folder / name).write_bytes(content)


def read_table(path: Path) -> pd.DataFrame:
    """One file as it is, with the column names of this module. Nothing is repaired here."""
    table = pd.read_csv(path, sep=";", decimal=",", encoding="utf-8-sig")
    unknown = set(table.columns) - set(NAMES) - {"timestamp"}
    if unknown:
        raise ValueError(f"{path.name}: unknown columns {sorted(unknown)}")
    table.index = pd.DatetimeIndex(
        pd.to_datetime(table.pop("timestamp"), format="%d/%m/%Y %H:%M"), name="time")
    return table.rename(columns=NAMES).astype(float)


def load(week: str, folder: Path = RAW) -> pd.DataFrame:
    """Cooling and heating of one week side by side, one row per minute."""
    return pd.concat([read_table(folder / name) for name in FILES[week]], axis=1)
