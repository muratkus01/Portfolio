"""Published curves of real chillers (EnergyPlus' Chillers.idf), to test the models against."""
from __future__ import annotations

import hashlib
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

URL = ("https://raw.githubusercontent.com/NatLabRockies/EnergyPlus/v24.2.0/"
       "datasets/Chillers.idf")
SHA256 = "c4fbba6b01ca544c6a6fc564b26dea259dcb44d0f508f2575d3274e1458ae972"
FILE = Path(__file__).resolve().parents[2] / "data/raw/energyplus/Chillers.idf"
WATER = 4186.0                                  # kJ per m3 and K
KINDS = "Centrifugal|Screw|Scroll|Reciprocating"


def download(path: Path = FILE) -> None:
    if path.exists():
        return
    with urllib.request.urlopen(URL, timeout=120) as answer:
        content = answer.read()
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise ValueError("Chillers.idf is not the file this project was built on")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)


@dataclass(frozen=True)
class Machine:
    """One chiller. Temperatures: x leaving chilled water, y entering condenser water."""
    name: str
    kind: str
    kw: float                                   # cooling at the reference temperatures
    cop: float
    reference: tuple[float, float]              # x, y
    flows: tuple[float, float]                  # m3/s, chilled water and condenser water
    capacity: np.ndarray                        # biquadratic, relative to `kw`
    eir: np.ndarray                             # biquadratic, power per cooling, relative
    part_load: np.ndarray                       # quadratic, power over load, relative
    x_range: tuple[float, float]
    y_range: tuple[float, float]
    lowest: float                               # smallest load the curve covers

    @staticmethod
    def _of(c: np.ndarray, x, y):
        return c[0] + c[1] * x + c[2] * x ** 2 + c[3] * y + c[4] * y ** 2 + c[5] * x * y

    def cooling(self, x, y):
        """kW at full load."""
        return self.kw * self._of(self.capacity, x, y)

    def full_load_cop(self, x, y):
        return self.cop / self._of(self.eir, x, y)

    def power_share(self, load):
        """Electricity relative to full load at the same temperatures."""
        c = self.part_load
        return (c[0] + c[1] * load + c[2] * load ** 2) / c.sum()

    def outer_temperatures(self, x, y):
        """Entering chilled water and leaving condenser water at full load, constant flows."""
        q = self.cooling(x, y)
        heat = q * (1 + 1 / self.full_load_cop(x, y))
        return x + q / (self.flows[0] * WATER), y + heat / (self.flows[1] * WATER)


def read(path: Path = FILE) -> list[Machine]:
    """All machines with a fixed size and a compressor type named in the file's summary."""
    text = path.read_text(encoding="latin-1")
    kinds = {m[1].strip(): m[2] for m in
             re.finditer(rf"^! (ElectricEIRChiller .+?)\s+({KINDS})\s", text, re.M)}
    bare = "\n".join(line.split("!")[0] for line in text.splitlines())
    objects = [[f.strip() for f in o.split(",")] for o in bare.split(";")]
    curves = {o[1].lower(): o for o in objects if o[0].lower().startswith("curve:")}
    machines = []
    for o in objects:
        if (o[0].lower() != "chiller:electric:eir" or o[1] not in kinds
                or "autosize" in (f.lower() for f in o[2:8])):
            continue
        kw, cop, x, y, chilled, condenser = map(float, o[2:8])
        capacity, eir, part = (curves[o[i].lower()] for i in (8, 9, 10))
        limits = [float(v) for v in eir[8:12]]
        machines.append(Machine(
            o[1].removeprefix("ElectricEIRChiller "), kinds[o[1]], kw / 1000, cop, (x, y),
            (chilled, condenser), np.array(capacity[2:8], float), np.array(eir[2:8], float),
            np.array(part[2:5], float), (limits[0], limits[1]), (limits[2], limits[3]),
            float(part[5])))
    return machines
