"""A learned household load forecast, as an alternative to the standard load profile.

Why not train on the household's own past. Every measured household in this project is one
year of 2010 data replayed on the 2024 to 2026 calendar (`htw.replay_on_calendar`), so the
household's 2024 is, day for day, the same measurement as its 2025 and 2026. A model fitted
on its own 2024 would have seen the test period. The model here is fitted on the OTHER HTW
households instead and then forecasts a household it has never seen, from that household's
own past load and the calendar. That is also what a supplier can do for a new customer: a
model trained on many households, fed with the customer's smart-meter history.

Information set. The forecast for step s is used by every rolling window that contains s;
the earliest such window starts at most 35.75 h before s (prices for day D+1 are known from
13:00 on day D, `baselines.rolling.price_known_end`). Every feature of step s is therefore
taken at least `MIN_LAG_STEPS` = 36 h before s: the load at the same quarter-hour 2, 3, 7 and
14 days earlier, the mean of the same quarter-hour over days 2 to 7, and the mean load of the
24 hours that end 36 h before s. Calendar features (quarter-hour of the local day, weekday,
Bavarian public holiday) are known in advance. Weather is not used: the load was measured in
2010, so the weather of 2024 to 2026 says nothing about it.

Model. LightGBM with squared error, early-stopped on a held-out fifth of the training
households, or, without LightGBM, a linear model by least squares on the same features with
one coefficient set per quarter-hour of the day. Both forecast in kW for a household scaled to
the same annual energy as the one forecast.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .slp import bavarian_holidays

LOCAL_TZ = "Europe/Berlin"
STEPS_PER_DAY = 96
MIN_LAG_STEPS = 36 * 4
LAG_DAYS = (2, 3, 7, 14)
FEATURES = ("slot", "weekday", "holiday", "lag_2d", "lag_3d", "lag_7d", "lag_14d",
            "slot_mean_2to7d", "mean_24h_before_lag")


def load_features(load: pd.Series) -> pd.DataFrame:
    """Features of every step of `load` (UTC 15-minute index), each from at least 36 h before.

    Rows whose lags reach before the start of `load` hold NaN.
    """
    x = load.to_numpy(dtype=float)
    n = len(x)

    def shifted(k: int) -> np.ndarray:
        out = np.full(n, np.nan)
        if k < n:
            out[k:] = x[:n - k]
        return out

    local = load.index.tz_convert(LOCAL_TZ)
    holidays = set().union(*(bavarian_holidays(y) for y in sorted(set(local.year))))
    f = pd.DataFrame(index=load.index)
    f["slot"] = (local.hour * 4 + local.minute // 15).to_numpy()
    f["weekday"] = local.weekday.to_numpy()
    f["holiday"] = np.isin(local.date, list(holidays)).astype(int)
    for d in LAG_DAYS:
        f[f"lag_{d}d"] = shifted(d * STEPS_PER_DAY)
    f["slot_mean_2to7d"] = np.mean([shifted(d * STEPS_PER_DAY) for d in range(2, 8)], axis=0)
    day_mean = pd.Series(x).rolling(STEPS_PER_DAY, min_periods=STEPS_PER_DAY).mean().to_numpy()
    f["mean_24h_before_lag"] = np.concatenate([np.full(MIN_LAG_STEPS, np.nan),
                                               day_mean[:n - MIN_LAG_STEPS]])[:n]
    return f[list(FEATURES)]


def training_frame(profiles: pd.DataFrame, households, start: str, end: str,
                   annual_kwh: float) -> pd.DataFrame:
    """Features and target of the given HTW households, replayed on local dates [start, end)."""
    from .htw import replay_on_calendar
    parts = []
    for h in households:
        load = replay_on_calendar(profiles[h], start, end, annual_kwh)
        f = load_features(load)
        f["target"] = load.to_numpy()
        f["household"] = h
        parts.append(f.dropna())
    return pd.concat(parts)


class LinearLoadModel:
    """Least squares on the lag features, one coefficient set per quarter-hour of the day,
    plus weekday and holiday offsets. The fallback when LightGBM is not installed."""

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "LinearLoadModel":
        y = np.asarray(y, dtype=float)
        slots = X["slot"].to_numpy()
        self.coef_ = {}
        for slot in np.unique(slots):
            m = slots == slot
            self.coef_[slot] = np.linalg.lstsq(self._design(X[m]), y[m], rcond=None)[0]
        return self

    @staticmethod
    def _design(X: pd.DataFrame) -> np.ndarray:
        lags = X[[c for c in FEATURES if c not in ("slot", "weekday", "holiday")]].to_numpy()
        wd = np.eye(7)[X["weekday"].to_numpy()]
        return np.column_stack([lags, wd, X["holiday"].to_numpy()])

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        out = np.empty(len(X))
        slots = X["slot"].to_numpy()
        for slot, coef in self.coef_.items():
            m = slots == slot
            out[m] = self._design(X[m]) @ coef
        return out


def fit_load_model(train: pd.DataFrame, model: str = "lightgbm", seed: int = 0):
    """Fit on a `training_frame`. model: "lightgbm" or "linear"."""
    X, y = train[list(FEATURES)], train["target"].to_numpy()
    if model == "linear":
        return LinearLoadModel().fit(X, y)
    if model != "lightgbm":
        raise ValueError(f"unknown model {model!r}")
    import lightgbm as lgb
    households = np.array(sorted(train["household"].unique()))
    rng = np.random.default_rng(seed)
    held = set(rng.choice(households, size=max(1, len(households) // 5), replace=False))
    val = train["household"].isin(held).to_numpy()
    params = dict(objective="regression", learning_rate=0.05, num_leaves=63,
                  min_child_samples=200, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.9, n_estimators=2000, random_state=seed,
                  deterministic=True, force_row_wise=True, n_jobs=4, verbose=-1)
    m = lgb.LGBMRegressor(**params)
    m.fit(X[~val], y[~val], eval_set=[(X[val], y[val])],
          categorical_feature=["weekday"],
          callbacks=[lgb.early_stopping(100, verbose=False)])
    return m


def predict_load(model, load: pd.Series) -> pd.Series:
    """The learned forecast for every step of `load`; where lags are missing (the first two
    weeks), the forecast is NaN and the caller falls back (`with_learned_load`)."""
    f = load_features(load)
    ok = f.notna().all(axis=1).to_numpy()
    out = np.full(len(load), np.nan)
    if ok.any():
        out[ok] = np.clip(model.predict(f[ok]), 0.0, None)
    return pd.Series(out, index=load.index, name="load_learned_kw")


def with_learned_load(df: pd.DataFrame, model) -> pd.DataFrame:
    """`df` with a `load_learned_kw` column: the learned forecast of `load_kw`, and the
    standard profile (`load_fc_kw`) where the forecast lacks two weeks of history."""
    out = df.copy()
    fc = predict_load(model, df["load_kw"])
    fallback = df["load_fc_kw"] if "load_fc_kw" in df else df["load_kw"]
    out["load_learned_kw"] = fc.fillna(fallback).to_numpy()
    return out
