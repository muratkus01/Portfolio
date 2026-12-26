"""Score the forecasts, plan the battery on each, and settle every plan at the realised price."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .battery import Battery, plan, settle
from .features import delivery_day
from .forecast import KNOWN_AT_GATE

REFERENCE = "linear"             # Project 02's best forecast known at the gate


def daily_value(forecasts: pd.DataFrame, price: pd.Series, bat: Battery) -> pd.DataFrame:
    """Net revenue in EUR per delivery day (rows) and forecast (columns)."""
    out = {}
    for day, rows in forecasts.groupby(delivery_day(forecasts.index)):
        real = price.reindex(rows.index).to_numpy(float)
        out[day] = {name: settle(*plan(rows[name].to_numpy(), bat), real, bat)
                    for name in forecasts.columns}
    return pd.DataFrame(out).T


def accuracy(forecasts: pd.DataFrame, price: pd.Series) -> pd.DataFrame:
    """Error per forecast over all hours, and how well it orders the hours of a day.

    `rank_correlation` is the mean over days of the Spearman correlation between forecast and
    realised prices: a battery earns from the order and spread of a day's hours, not from
    their level.
    """
    day = delivery_day(forecasts.index)
    real = price.reindex(forecasts.index)
    ranks = real.groupby(day).rank()
    rows = {}
    for name in forecasts.columns:
        err = forecasts[name] - real
        r = pd.DataFrame({"f": forecasts[name].groupby(day).rank(), "p": ranks})
        rho = r.groupby(day).apply(lambda g: g["f"].corr(g["p"]))
        rows[name] = {"mae_eur_mwh": err.abs().mean(), "rmse_eur_mwh": np.sqrt((err ** 2).mean()),
                      "bias_eur_mwh": err.mean(), "rank_correlation": rho.mean(),
                      "negative_hours": int((real < 0).sum()),
                      "negative_hours_caught": int(((real < 0) & (forecasts[name] < 0)).sum())}
    return pd.DataFrame(rows).T


def value_table(daily: pd.DataFrame, bat: Battery) -> pd.DataFrame:
    """Net revenue per forecast and its share of what the realised price would have earned."""
    total = daily.sum()
    return pd.DataFrame({
        "known_at_gate": [KNOWN_AT_GATE[n] for n in daily.columns],
        "net_revenue_eur": total,
        "net_revenue_eur_per_mw": total / bat.power_mw,
        "capture_pct": 100 * total / total["realised price"],
        "days_with_loss": (daily < 0).sum(),
        "days": len(daily)}, index=daily.columns)


def paired_differences(daily: pd.DataFrame, reference: str = REFERENCE, block_days: int = 7,
                       draws: int = 5000, seed: int = 0) -> pd.DataFrame:
    """Each forecast's net revenue minus the reference's on the same days, EUR for the period,
    with a 95 % interval from a circular block bootstrap over days."""
    diff = daily.drop(columns=reference).sub(daily[reference], axis=0)
    n = len(diff)
    starts = np.random.default_rng(seed).integers(0, n, (draws, int(np.ceil(n / block_days))))
    rows = (starts[:, :, None] + np.arange(block_days)).reshape(draws, -1)[:, :n] % n
    totals = diff.to_numpy()[rows].sum(axis=1)
    low, high = np.percentile(totals, [2.5, 97.5], axis=0)
    return pd.DataFrame({"reference": reference, "difference_eur": diff.sum(),
                         "ci_low_eur": low, "ci_high_eur": high,
                         "days_better": (diff > 0).sum(), "days_worse": (diff < 0).sum()})


def quantile_table(q: pd.DataFrame, price: pd.Series) -> pd.DataFrame:
    """Pinball loss and the share of hours at or below each quantile."""
    y = price.reindex(q.index).to_numpy(float)
    rows = [{"quantile": a, "pinball_eur_mwh": np.mean(np.maximum(a * (y - q[a]),
                                                                  (a - 1) * (y - q[a]))),
             "observed_share_below": float(np.mean(y <= q[a]))} for a in q.columns]
    return pd.DataFrame(rows).set_index("quantile")
