"""One year of prices, weather and CO2 intensity next to the dairy's two measured weeks."""
from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .dairy import CIRCUITS, HOT_WATER, load

RAW = Path(__file__).resolve().parents[2] / "data/raw/year"
ZONE = "Europe/Berlin"
CHARTS = "https://api.energy-charts.info"
PLACE = (49.87, 8.65)                       # Darmstadt
URLS = {
    "price": CHARTS + "/price?bzn=DE-LU&start={y}-01-01&end={n}-01-01",
    "co2": CHARTS + "/co2eq?country=de&start={y}-01-01&end={n}-01-01",
    "weather": ("https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
                "&start_date={p}-12-31&end_date={y}-12-31&hourly=temperature_2m&timezone=UTC"),
}
DEMAND = [kw for name, (_, kw) in HOT_WATER.items() if name != "surplus"]


def _fetch(kind: str, year: int, folder: Path) -> dict:
    path = folder / f"{kind}_{year}.json"
    if not path.exists():
        url = URLS[kind].format(y=year, n=year + 1, p=year - 1, lat=PLACE[0], lon=PLACE[1])
        with urllib.request.urlopen(url, timeout=120) as answer:
            content = answer.read()
        json.loads(content)
        folder.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return json.loads(path.read_text(encoding="utf-8"))


def _hourly(seconds, values, index: pd.DatetimeIndex, name: str) -> np.ndarray:
    series = pd.Series(np.asarray(values, float), pd.to_datetime(seconds, unit="s", utc=True))
    out = series.resample("h").mean().reindex(index)
    if out.isna().any():
        raise ValueError(f"{name}: {int(out.isna().sum())} hours are missing")
    return out.to_numpy()


def market(year: int, folder: Path = RAW) -> pd.DataFrame:
    """Hourly means in UTC for one calendar year in Germany."""
    start, end = (pd.Timestamp(f"{y}-01-01", tz=ZONE).tz_convert("UTC") for y in (year, year + 1))
    index = pd.date_range(start, end, freq="h", inclusive="left")
    price, co2 = _fetch("price", year, folder), _fetch("co2", year, folder)
    weather = _fetch("weather", year, folder)["hourly"]
    seconds = pd.DatetimeIndex(weather["time"]).tz_localize("UTC").as_unit("s").asi8
    return pd.DataFrame({
        "spot": _hourly(price["unix_seconds"], price["price"], index, "price"),        # EUR/MWh
        "co2_g": _hourly(co2["unix_seconds"], co2["co2eq"], index, "co2"),             # g/kWh
        "outdoor": _hourly(seconds, weather["temperature_2m"], index, "weather")}, index)


def profiles(folder: Path | None = None) -> dict[str, pd.DataFrame]:
    """Hourly means of cooling and hot water (without the surplus) of the measured weeks."""
    out = {}
    for week in ("winter", "summer"):
        x = load(week, folder) if folder else load(week)
        x = x.resample("h").mean()
        out[week] = pd.DataFrame({"cooling": x[[c.load for c in CIRCUITS.values()]].sum(axis=1),
                                  "hot": x[DEMAND].sum(axis=1)})
    return out


def expected(profile: pd.DataFrame) -> pd.DataFrame:
    """Forecast for a measured week: the mean of the other days of the same kind, hour by hour.

    Workdays from the other four, a weekend day from the other one. A day never forecasts
    itself, although the year repeats the week.
    """
    days = profile.to_numpy().reshape(7, 24, -1)
    out = np.empty_like(days)
    for d in range(7):
        same = [k for k in range(7) if k != d and (k < 5) == (d < 5)]
        out[d] = days[same].mean(axis=0)
    return pd.DataFrame(out.reshape(profile.shape), profile.index, profile.columns)


def repeat(weeks: dict[str, pd.DataFrame], index: pd.DatetimeIndex) -> pd.DataFrame:
    """The summer week in April to September, the winter week otherwise, by local hour."""
    local = index.tz_convert(ZONE)
    at = local.dayofweek * 24 + local.hour
    summer = (local.month >= 4) & (local.month <= 9)
    return pd.DataFrame(np.where(summer[:, None], weeks["summer"].to_numpy()[at],
                                 weeks["winter"].to_numpy()[at]),
                        index, weeks["winter"].columns)


def build(year: int, folder: Path = RAW) -> pd.DataFrame:
    """Everything a controller or the simulation needs, one row per hour."""
    x = market(year, folder)
    weeks = profiles()
    actual = repeat(weeks, x.index)
    forecast = repeat({k: expected(v) for k, v in weeks.items()}, x.index)
    return x.join(actual).join(forecast.add_suffix("_forecast"))
