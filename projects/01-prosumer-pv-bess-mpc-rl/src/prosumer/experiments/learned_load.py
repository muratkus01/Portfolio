"""Experiment: does a learned load forecast buy back the load share of B3's gap?

The deployable B3 forecasts the household's load with the standard load profile. Perfect
load (with perfect PV) closes about 6 points of the gap to B2 (`rolling_eval`). Here B3 runs
on the same household (H28) and test period with a load forecast learned on the other HTW
households (`data.learned_load`), and, as a naive rung, with last week's load. B1 and B2 are
recomputed with it, so the summary must match the main evaluation's for those two.

Outputs in `out_dir`: the rolling evaluation's four tables, and
`load_forecast_accuracy.csv` (MAE, RMSE and bias of each load forecast over the test period).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from ..baselines.rolling import InformationModel
from ..data import learned_load as ll
from .rolling_eval import LOCAL_TZ, Variant, run_rolling_eval

VARIANTS = (
    Variant("B3 NWP PV, perfect load, fitted TV",
            InformationModel(load_forecast="perfect"), "fitted"),
    Variant("B3 perfect PV, learned load, fitted TV",
            InformationModel(pv_forecast="perfect", load_forecast="learned"), "fitted"),
    Variant("B3 NWP PV, learned load, fitted TV",
            InformationModel(load_forecast="learned"), "fitted"),
    Variant("B3 perfect PV, persistence load, fitted TV",
            InformationModel(pv_forecast="perfect", load_forecast="persistence"), "fitted"),
    Variant("B3 NWP PV, persistence load, fitted TV",
            InformationModel(load_forecast="persistence"), "fitted"),
)
"""Each load forecast with perfect and with NWP PV. The standard profile's two rows are in the
main evaluation (`rolling_eval`), as is perfect load with perfect PV; perfect load with NWP PV
is not, so it runs here."""


def forecast_accuracy(df: pd.DataFrame, test_start: str = "2025-01-01") -> pd.DataFrame:
    """MAE, RMSE and mean error (forecast minus load) in kW of each load forecast column."""
    te = df[df.index >= pd.Timestamp(test_start).tz_localize(LOCAL_TZ)]
    y = te["load_kw"].to_numpy()
    week = 7 * 96
    full = df["load_kw"].to_numpy()
    persistence = np.concatenate([full[:week], full[:-week]])[df.index >= te.index[0]]
    rows = {"standard load profile": te["load_fc_kw"].to_numpy(),
            "persistence (last week)": persistence,
            "learned": te["load_learned_kw"].to_numpy()}
    return pd.DataFrame({name: {"MAE kW": np.abs(f - y).mean(),
                                "RMSE kW": np.sqrt(((f - y) ** 2).mean()),
                                "bias kW": (f - y).mean()}
                         for name, f in rows.items()}).T


def run_learned_load(data: str | Path, htw: str | Path, screen: str | Path,
                     out_dir: str | Path | None = None, household: str = "H28",
                     model: str = "lightgbm", variants=VARIANTS,
                     train=("2024-01-01", "2025-01-01"), annual_kwh: float = 3221.0
                     ) -> dict[str, pd.DataFrame]:
    """annual_kwh: the energy every training household is scaled to, as `household` was
    (`data.dataset.with_measured_load`). train: the calendar the training households are
    replayed on; the test period starts where it ends, as in `rolling_eval`."""
    df = pd.read_parquet(data)
    profiles = pd.read_parquet(htw)
    scr = pd.read_csv(screen, index_col=0)
    others = [h for h in scr.index if not scr.loc[h, "pv_suspect"] and h != household]
    frame = ll.training_frame(profiles, others, train[0], train[1], annual_kwh)
    fitted = ll.fit_load_model(frame, model=model)
    df = ll.with_learned_load(df, fitted)

    acc = forecast_accuracy(df, test_start=train[1])
    res = run_rolling_eval(df, train=train, test_start=train[1], variants=variants,
                           out_dir=out_dir)
    if out_dir is not None:
        acc.round(4).to_csv(Path(out_dir) / "load_forecast_accuracy.csv")
        pd.Series({"household": household, "training households": len(others),
                   "training rows": len(frame), "model": model,
                   "trees": getattr(fitted, "best_iteration_", None)},
                  name="value").to_csv(Path(out_dir) / "learned_load_meta.csv")
    res["accuracy"] = acc
    return res
