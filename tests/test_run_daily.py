"""The daily schedule run (`deploy/run_daily.py`). Offline: prices and weather are faked."""
from __future__ import annotations

import importlib.util
import json
import sqlite3
import urllib.error
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("pvlib")

_SPEC = importlib.util.spec_from_file_location(
    "run_daily", Path(__file__).resolve().parents[1] / "deploy" / "run_daily.py")
run_daily = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(run_daily)

DAY = "2026-03-10"
NOW = datetime(2026, 3, 20, 14, 0, tzinfo=timezone.utc)


def _prices(values) -> pd.DataFrame:
    index = run_daily.delivery_steps(DAY)[:len(values)]
    return pd.DataFrame({"price_eur_per_mwh": np.asarray(values, float)}, index=index)


def _weather(start: str, end: str, **_) -> pd.DataFrame:
    index = pd.date_range(start, end, freq="1h", inclusive="left", tz="UTC")
    sun = np.where((index.hour >= 7) & (index.hour <= 15), 400.0, 0.0)
    return pd.DataFrame({"ghi": sun, "dni": sun, "dhi": sun * 0.3, "temp_air": 8.0,
                         "wind_speed": 7.0}, index=index)


@pytest.fixture
def offline(monkeypatch):
    """Replace every network source. Returns a setter for the price response."""
    table = pd.DataFrame({c: np.full(96, 100.0) for c in (
        f"{s}_{d}" for s in ("winter", "summer", "transition")
        for d in ("saturday", "sunday", "weekday"))})
    monkeypatch.setattr(run_daily, "fetch_h0_table", lambda *_: table)
    monkeypatch.setattr(run_daily, "fetch_weather_forecast", _weather)
    monkeypatch.setattr(run_daily, "fetch_weather_latest", _weather)

    def set_prices(response) -> None:
        def fake(start, end, cache_dir):
            if isinstance(response, Exception):
                raise response
            return response
        monkeypatch.setattr(run_daily, "day_ahead_price", fake)

    set_prices(_prices(60 + 50 * np.sin(np.arange(96) / 96 * 4 * np.pi)))
    return set_prices


def _runs(out: Path) -> tuple[list[dict], int]:
    with closing(sqlite3.connect(out / "schedules.sqlite")) as con:
        con.row_factory = sqlite3.Row
        runs = [dict(r) for r in con.execute("SELECT * FROM runs")]
        steps = con.execute("SELECT COUNT(*) FROM schedule").fetchone()[0]
    return runs, steps


@pytest.mark.parametrize("solver", ["highs", "cbc"])
def test_schedule_is_written_with_96_values(offline, tmp_path, solver):
    assert run_daily.main(["--date", DAY, "--out", str(tmp_path), "--solver", solver],
                          now=NOW) == 0
    (run,), steps = _runs(tmp_path)
    assert steps == run["n_steps"] == 96
    assert run["status"] == "ok" and run["solve_time_s"] > 0
    assert len(run["input_hash"]) == 64
    line = json.loads((tmp_path / "run_daily.log").read_text(encoding="utf-8"))
    assert line["run_id"] == run["run_id"]


def test_same_inputs_give_the_same_hash(offline, tmp_path):
    for _ in range(2):
        run_daily.main(["--date", DAY, "--out", str(tmp_path)], now=NOW)
    first, second = _runs(tmp_path)[0]
    assert first["input_hash"] == second["input_hash"]


_HOLE = np.r_[np.arange(40.0), np.nan, np.arange(55.0)]


@pytest.mark.parametrize("response, word", [
    (_prices([]), "missing"),                                   # nothing published
    (_prices(np.arange(92.0)), "missing"),                      # series ends early
    (_prices(_HOLE), "missing"),                                # one null value
    (urllib.error.HTTPError("url", 404, "no data", {}, None), "missing"),
    (_prices(np.full(96, 42.0)), "constant"),
    (_prices(np.zeros(96)), "constant"),
])
def test_abort_on_missing_or_constant_prices(offline, tmp_path, capsys, response, word):
    offline(response)
    assert run_daily.main(["--date", DAY, "--out", str(tmp_path)], now=NOW) == 2
    (run,), steps = _runs(tmp_path)
    assert steps == 0
    assert run["status"] == "aborted" and word in run["message"]
    assert word in capsys.readouterr().err


def test_without_a_date_it_waits_for_13_local(offline, tmp_path):
    before = datetime(2026, 3, 9, 11, 30, tzinfo=timezone.utc)      # 12:30 in Berlin
    assert run_daily.main(["--out", str(tmp_path)], now=before) == 2
    after = datetime(2026, 3, 9, 12, 30, tzinfo=timezone.utc)
    assert run_daily.default_delivery_date(after) == DAY


def test_incomplete_weather_forecast_aborts(offline, tmp_path, monkeypatch):
    monkeypatch.setattr(run_daily, "fetch_weather_forecast",
                        lambda *a, **k: _weather(*a).iloc[:30])
    assert run_daily.main(["--date", DAY, "--out", str(tmp_path)], now=NOW) == 2
    assert "weather forecast" in _runs(tmp_path)[0][0]["message"]


def test_clock_change_days_have_their_own_length():
    assert len(run_daily.delivery_steps("2026-03-29")) == 92
    assert len(run_daily.delivery_steps("2026-10-25")) == 100
