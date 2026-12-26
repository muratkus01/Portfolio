"""docs/11-results-in-sql.md against the CSVs.

Builds the DuckDB file from the committed report CSVs, runs every ```sql block in the doc,
checks that the output block printed below it is exactly what the query returns now, and
checks the same numbers against an independent pandas computation straight from the CSVs.
Skipped when duckdb is not installed (optional dev dependency: pip install duckdb).
"""
from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import pandas as pd
import pytest

duckdb = pytest.importorskip("duckdb")

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "11-results-in-sql.md"
P1 = ROOT / "projects" / "01-prosumer-pv-bess-mpc-rl" / "reports"
P2 = ROOT / "projects" / "02-utility-hybrid-plant-dispatch" / "reports"
P3 = ROOT / "projects" / "03-probabilistic-forecast-to-bid" / "reports"

_spec = importlib.util.spec_from_file_location("build_results_db", ROOT / "scripts" / "build_results_db.py")
build_results_db = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(build_results_db)


@pytest.fixture(scope="module")
def con(tmp_path_factory):
    db = tmp_path_factory.mktemp("results") / "results.duckdb"
    build_results_db.build(db)
    c = duckdb.connect(str(db), read_only=True)
    yield c
    c.close()


def doc_blocks() -> list[tuple[str, str]]:
    """(sql, printed output) per query, in document order."""
    text = DOC.read_text(encoding="utf-8")
    sql = re.findall(r"```sql\n(.*?)```", text, flags=re.S)
    out = re.findall(r"```text\n(.*?)```", text, flags=re.S)
    assert len(sql) == len(out), "every sql block needs a text block with its output"
    return list(zip(sql, out))


# ---- the same numbers, computed with pandas straight from the CSVs ------------------------

CAP = "B3 NWP PV, SLP load, fitted TV"


def expected_1() -> pd.DataFrame:
    parts = []
    for hh in ("H28", "H31"):
        d = pd.read_csv(P1 / f"rolling_eval_htw_{hh}" / "rolling_eval_monthly_capture.csv")
        parts.append(pd.DataFrame({"household": hh, "month": d["timestamp"], "capture_pct": d[CAP]}))
    m = pd.concat(parts, ignore_index=True)
    m = m[(m["month"] >= "2025-01") & (m["month"] <= "2025-06")].copy()  # WHERE runs before the window
    m["rank_in_household"] = m.groupby("household")["capture_pct"].rank(method="min", ascending=False)
    m["rank_in_month"] = m.groupby("month")["capture_pct"].rank(method="min", ascending=False)
    return m.sort_values(["household", "month"]).reset_index(drop=True)


def expected_2() -> pd.DataFrame:
    d = pd.read_csv(P1 / "rolling_eval_htw_H28" / "rolling_eval_summary.csv", index_col=0)
    d = d.sort_values("net cost EUR", ascending=False)
    return pd.DataFrame({
        "rung": d.index,
        "net_cost_eur": d["net cost EUR"].to_numpy(),
        "cost_change_vs_b1_eur": (d["net cost EUR"] - d["net cost EUR"].iloc[0]).to_numpy(),
        "capture_pct": d["capture of B1->B2 %"].to_numpy(),
    })


def expected_3() -> pd.DataFrame:
    rows = []
    for name in ("afrr_2024-01-01_30d", "afrr_2024-07-01_30d", "afrr_2025-01-01_30d", "afrr_2025-07-01_30d"):
        d = pd.read_csv(P2 / f"{name}.csv")
        rows.append({
            "window_start": pd.Timestamp(d["window_start_berlin"].iloc[0][:10]),
            "up_price_eur_mw_h": d["afrr_up_price_mean_eur_mw_h"].iloc[0],
        })
    w = pd.DataFrame(rows).drop_duplicates().sort_values("window_start").reset_index(drop=True)
    w["rolling_mean_2"] = w["up_price_eur_mw_h"].rolling(2, min_periods=1).mean()
    return w


def expected_4() -> pd.DataFrame:
    d = pd.read_csv(P2 / "ladder_2025-01-01_30d.csv").sort_values("rung").reset_index(drop=True)
    return pd.DataFrame({
        "rung": d["rung"],
        "net_revenue_eur": d["net_revenue_eur"],
        "gain_vs_b0_eur": d["net_revenue_eur"] - d["net_revenue_eur"].iloc[0],
    })


def expected_5() -> pd.DataFrame:
    d = pd.read_csv(P2 / "afrr_2025_fast.csv")
    d = d[d["rung"].str.startswith("B2")].copy()
    d["overbuild"] = d["overbuild"].round(2)
    on = d[d["afrr"] == "on"].set_index(["conn_mw", "overbuild", "rung"])["net_revenue_eur"]
    off = d[d["afrr"] == "off"].set_index(["conn_mw", "overbuild", "rung"])["net_revenue_eur"]
    out = pd.DataFrame({"with_afrr_eur": on, "without_afrr_eur": off})
    out["afrr_gain_eur"] = out["with_afrr_eur"] - out["without_afrr_eur"]
    return out.reset_index().sort_values("conn_mw").reset_index(drop=True)


STAGE_ORDER = ["DA", "ID-12h", "ID-6h", "ID-2h", "ID-0.5h"]


def expected_6() -> pd.DataFrame:
    d = pd.read_csv(P3 / "test" / "forecast_by_stage.csv")
    d["rung_group"] = d["rung"].where(~d["rung"].str.startswith("F3"), "F3 learned")
    g = d.groupby(["stage", "rung_group"], as_index=False)["pinball"].mean()
    g["rank_in_stage"] = g.groupby("stage")["pinball"].rank(method="min")
    f0 = g[g["rung_group"] == "F0 climatology"].set_index("stage")["pinball"]
    g["vs_f0"] = g["pinball"] - g["stage"].map(f0)
    g["o"] = g["stage"].map(STAGE_ORDER.index)
    return g.sort_values(["o", "rank_in_stage"]).drop(columns="o").reset_index(drop=True)


def expected_7() -> pd.DataFrame:
    t = pd.read_csv(P3 / "test" / "forecast_by_stage.csv")
    v = pd.read_csv(P3 / "validation" / "forecast_by_stage.csv")
    m = t.merge(v, on=["rung", "stage"], suffixes=("_t", "_v"))
    m = m[m["stage"] == "DA"]
    out = pd.DataFrame({
        "rung": m["rung"], "validation_pinball": m["pinball_v"], "test_pinball": m["pinball_t"],
        "shift": m["pinball_t"] - m["pinball_v"],
    })
    return out.sort_values("rung").reset_index(drop=True)


# expected frame, and the rounding of each numeric column in the SQL (decimal places)
EXPECTED = [
    (expected_1, {"capture_pct": 1, "rank_in_household": 0, "rank_in_month": 0}),
    (expected_2, {"net_cost_eur": 4, "cost_change_vs_b1_eur": 2, "capture_pct": 4}),
    (expected_3, {"up_price_eur_mw_h": 2, "rolling_mean_2": 2}),
    (expected_4, {"net_revenue_eur": 0, "gain_vs_b0_eur": 0}),
    (expected_5, {"overbuild": 2, "with_afrr_eur": 0, "without_afrr_eur": 0, "afrr_gain_eur": 0}),
    (expected_6, {"pinball": 4, "rank_in_stage": 0, "vs_f0": 4}),
    (expected_7, {"validation_pinball": 4, "test_pinball": 4, "shift": 4}),
]


def test_doc_has_five_to_eight_queries_and_two_window_functions():
    blocks = doc_blocks()
    assert 5 <= len(blocks) <= 8
    assert len(blocks) == len(EXPECTED), "add the pandas check for every documented query"
    assert sum("OVER (" in sql for sql, _ in blocks) >= 2


@pytest.mark.parametrize("i", range(len(EXPECTED)))
def test_query_matches_doc_output_and_pandas(con, i):
    sql, printed = doc_blocks()[i]
    got = con.execute(sql).df()

    # 1. the output printed in the doc is what the query returns now
    assert got.to_string(index=False).strip() == printed.strip()

    # 2. the numbers equal an independent pandas computation from the CSVs
    make, places = EXPECTED[i]
    want = make()
    assert list(got.columns) == list(want.columns)
    assert len(got) == len(want)
    for col in got.columns:
        if col in places:
            tol = 0.5 * 10 ** -places[col] + 1e-9
            assert (got[col].to_numpy() == pytest.approx(want[col].to_numpy(), abs=tol)), col
        else:
            assert [str(x) for x in got[col]] == [str(x) for x in want[col]], col


def test_queries_do_not_depend_on_the_machines_time_zone(con):
    """DuckDB reads a timestamp with an offset as an instant and casts it to a date in the
    session's time zone, by default the machine's: a Berlin midnight cast that way is the
    day before on a machine in UTC."""
    zones = ("Europe/Berlin", "UTC", "America/New_York")
    for i, (sql, _) in enumerate(doc_blocks()):
        got = []
        for zone in zones:
            session = con.cursor()
            session.execute(f"SET TimeZone = '{zone}'")
            got.append(session.execute(sql).df().to_string(index=False))
        assert got == [got[0]] * len(zones), f"query {i + 1}"


def test_build_names_every_report_csv(con):
    names = {r[0] for r in con.execute("SELECT table_name FROM information_schema.tables").fetchall()}
    csvs = build_results_db.report_csvs()
    assert len(csvs) >= 100
    assert {build_results_db.table_name(p) for p in csvs} == names
    n = con.execute('SELECT COUNT(*) FROM p03_test_forecast_by_stage').fetchone()[0]
    assert n == len(pd.read_csv(P3 / "test" / "forecast_by_stage.csv"))
