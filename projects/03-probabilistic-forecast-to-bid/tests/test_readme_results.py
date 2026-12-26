"""The README's results against the committed tables in reports/.

Every result table in README section 2 must hold what its CSV holds, cell by cell, to the
precision it prints. Every number in the key results of section 0, and the numbers the prose
of section 2 quotes, must be the value its CSV gives, in the sentence of its own window, rung
and policy; and the claims made about the tables (rankings, signs, intervals) must hold in
them. A number in section 0 that no check below accounts for fails the suite, so an edited
or invented figure cannot slip in. Offline: this reads files only.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PROJECT = Path(__file__).resolve().parents[1]
README = (PROJECT / "README.md").read_text(encoding="utf-8")
REPORTS = PROJECT / "reports"
F0, F1, F2, F4 = "F0 climatology", "F1 persistence", "F2 linear quantile", "F4 TSO forecast"
SEEDS = ("F3 seed 0", "F3 seed 1", "F3 seed 2")
B0, B1, B3 = "B0 day-ahead only", "B1 intraday to median", "B3 deadband intraday"
STAGES = ("DA", "ID-12h", "ID-6h", "ID-2h", "ID-0.5h")
WINDOWS = ("validation", "test")


def csv(window: str, name: str) -> pd.DataFrame:
    return pd.read_csv(REPORTS / window / f"{name}.csv")


def section(title: str) -> str:
    """The README text from a heading to the next heading of the same or higher level."""
    m = re.search(rf"^(#+) {re.escape(title)}\s*$", README, re.M)
    assert m, f"README heading {title!r} not found"
    level = len(m.group(1))
    rest = README[m.end():]
    end = re.search(rf"^#{{1,{level}}} ", rest, re.M)
    return rest[: end.start()] if end else rest


def flat(text: str) -> str:
    """Prose with its line breaks joined, so a sentence can be matched across lines."""
    return re.sub(r"\s+", " ", text)


def table(text: str) -> dict[str, list[str]]:
    """The first markdown table in `text`, as first cell -> the other cells."""
    rows = [l for l in text.splitlines() if l.startswith("|")]
    assert len(rows) > 2, "no table found"
    out = {}
    for row in rows[2:]:
        cells = [c.strip() for c in row.strip().strip("|").split("|")]
        out[cells[0]] = cells[1:]
    return out


def num(x: float, nd: int = 0, sign: bool = False) -> str:
    """A number as the README prints it: thousands separated by commas."""
    s = f"{x:{'+' if sign else ''},.{nd}f}"
    return s


def eur_m(x: float) -> str:
    return f"{x / 1e6:.2f}"


def pol(window: str) -> pd.DataFrame:
    return csv(window, "policies").set_index(["rung", "policy"])


def fbs(window: str) -> pd.DataFrame:
    return csv(window, "forecast_by_stage").set_index(["rung", "stage"])


def f3_median(df: pd.DataFrame, stage: str, col: str) -> float:
    return float(np.median([df.loc[(s, stage), col] for s in SEEDS]))


def liquidity_gain(window: str, rung: str, policy: str, spread: float) -> float:
    q = csv(window, "liquidity")
    q = q[q["half_spread_eur_mwh"] == spread].set_index(["rung", "policy"])["net_revenue"]
    return float(q[(rung, policy)] - q[(rung, B0)])


# ------------------------------------------------------------------ section 2 tables


def test_forecast_quality_table_equals_the_test_window_csv():
    df = fbs("test")
    rows = table(section("2.1 Forecast quality"))
    assert set(rows) == {F0, F1, F2, "F3 gradient boosting", F4}
    for label, cells in rows.items():
        def v(stage, col):
            if label.startswith("F3"):
                return f3_median(df, stage, col)
            return float(df.loc[(label, stage), col])
        want = [num(v(s, "pinball"), 2) for s in STAGES]
        want.append(num(v("DA", "MAE"), 2))
        want.append(" / ".join(num(v("DA", f"coverage_q{q}"), 2) for q in (10, 50, 90)))
        want.append(num(v("DA", "bias"), 2, sign=True))
        assert cells == want, label


def test_market_value_table_equals_the_test_window_csvs():
    p = pol("test")
    vof = csv("test", "value_of_forecast").set_index(["rung", "policy"])
    rows = table(section("2.2 Value in the market"))
    assert set(rows) == {F0, F1, F2, *SEEDS, F4, "REF zero imbalance"}
    for label, cells in rows.items():
        if label == "REF zero imbalance":
            r = p.loc[("perfect", label)]
            assert cells == [num(r["net_revenue"]), "", "", num(r["imbalance_mwh"]), ""]
            continue
        want = [num(p.loc[(label, b), "net_revenue"]) for b in (B0, B1, B3)]
        want.append(num(p.loc[(label, B0), "imbalance_mwh"]))
        if label == F0:
            want.append("")
        else:
            g = vof.loc[(label, B0)]
            want.append(f"{num(g['gain_vs_F0_eur'], sign=True)} "
                        f"({num(g['ci90_low'], sign=True)} to {num(g['ci90_high'], sign=True)})")
        assert cells == want, label


def test_bias_and_alignment_table_equals_both_windows():
    ea = {w: csv(w, "error_alignment").set_index("rung") for w in WINDOWS}
    rows = table(section("2.3 Why euros do not simply follow skill"))
    assert set(rows) == {F0, F1, F2, "F3 seed 0", F4}
    for label, cells in rows.items():
        want = [" / ".join(f"{ea[w].loc[label, 'corr_error_spread']:.4f}" for w in WINDOWS)]
        for col in ("bias_part_eur", "alignment_part_eur", "b0_minus_ref_eur"):
            want.append(" / ".join(num(ea[w].loc[label, col], sign=True) for w in WINDOWS))
        assert cells == want, label
        # The split is exact: bias plus alignment is the total.
        for w in WINDOWS:
            r = ea[w].loc[label]
            assert r["bias_part_eur"] + r["alignment_part_eur"] == pytest.approx(
                r["b0_minus_ref_eur"], abs=1.0)


def test_liquidity_table_equals_both_windows():
    rows = table(section("2.4 Intraday correction and liquidity"))
    spreads = (0.0, 0.5, 1.0, 3.0, 6.0)
    want_rows = {f"{r}, {w}": [num(liquidity_gain(w, r, B1, s), sign=True) for s in spreads]
                 for r in (F4, "F3 seed 0") for w in WINDOWS}
    # The README prints negative numbers without a plus sign and positive ones with it.
    assert rows == want_rows


# ------------------------------------------------------------------ section 0 and prose


def claims() -> list[tuple[str, str]]:
    """(text the README must contain, where the number comes from)."""
    out = []
    t, v = fbs("test"), fbs("validation")
    out += [(f"LightGBM (F3) has a pinball loss of {f3_median(t, 'DA', 'pinball'):.2f} MW", "F3 DA"),
            (f"{t.loc[(F0, 'DA'), 'pinball']:.2f} MW for climatology", "F0 DA"),
            (f"{t.loc[(F1, 'DA'), 'pinball']:.2f} MW for persistence", "F1 DA")]
    seeds_da = [t.loc[(s, "DA"), "pinball"] for s in SEEDS]
    out.append((f"agree to within {max(seeds_da) - min(seeds_da):.3f} MW", "F3 seed spread"))
    out += [(f"{t.loc[(F4, 'DA'), 'pinball']:.2f} MW at day-ahead, "
             f"{t.loc[(F4, 'ID-0.5h'), 'pinball']:.2f} MW half an hour before delivery, "
             f"against {f3_median(t, 'ID-0.5h', 'pinball'):.2f} MW for F3", "F4 and F3")]

    p, pv = pol("test"), pol("validation")
    b0 = {r: p.loc[(r, B0), "net_revenue"] for r in (F0, F1, F2, F4, *SEEDS)}
    f3 = sorted(eur_m(b0[s]) for s in SEEDS)
    out.append((f"TSO forecast {eur_m(b0[F4])} M EUR, LightGBM {f3[0]} to {f3[-1]} M, "
                f"linear {eur_m(b0[F2])} M, climatology {eur_m(b0[F0])} M, "
                f"persistence {eur_m(b0[F1])} M", "B0 test"))
    vof = csv("test", "value_of_forecast").set_index(["rung", "policy"]).loc[(F4, B0)]
    out.append((f"{num(vof['gain_vs_F0_eur'], sign=True)} EUR "
                f"({num(vof['ci90_low'], sign=True)} to {num(vof['ci90_high'], sign=True)})",
                "F4 gain test"))

    ea = {w: csv(w, "error_alignment").set_index("rung") for w in WINDOWS}
    out.append((f"by {ea['validation'].loc[F0, 'mean_spread_eur_mwh']:.2f} and "
                f"{ea['test'].loc[F0, 'mean_spread_eur_mwh']:.2f} EUR/MWh in the two windows",
                "mean spread"))
    out.append((f"({ea['validation'].loc[F4, 'corr_error_spread']:.4f} and "
                f"{ea['test'].loc[F4, 'corr_error_spread']:.4f})", "F4 correlation"))
    out.append((f"independently of that spread ({ea['validation'].loc[F0, 'corr_error_spread']:.4f})",
                "F0 correlation validation"))
    out.append((f"earned it {num(ea['validation'].loc[F0, 'bias_part_eur'])} EUR", "F0 bias val"))
    out.append((f"carries {num(p.loc[(F0, B0), 'imbalance_mwh'])} MWh of imbalance", "F0 imbalance"))

    g0 = {r: liquidity_gain("test", r, B1, 0.0) for r in (F4, *SEEDS)}
    f3g = sorted(g0[s] for s in SEEDS)
    out.append((f"{num(g0[F4])} EUR and {num(float(np.median(f3g)))} EUR "
                f"(median of three seeds, {num(f3g[-1])} to {num(f3g[0])})", "B1 at zero"))
    q = csv("test", "liquidity")
    b3 = {(r, s): liquidity_gain("test", r, B3, s)
          for r in q["rung"].unique() for s in q["half_spread_eur_mwh"].unique()}
    best = max(b3, key=b3.get)
    assert best == (F1, 0.0), best
    f4b3 = sorted(v for (r, s), v in b3.items() if r == F4)
    out.append((f"gains at most {num(b3[best])} EUR (persistence, 2026, at a zero half-spread) "
                f"and loses {num(-f4b3[-1])} to {num(-f4b3[0])} EUR with the TSO forecast",
                "B3"))

    # Section 1, the quoted settings and the ceiling.
    out.append((f"perfect knowledge of output and prices, {num(p.loc[('perfect', 'CEIL perfect speculation'), 'net_revenue'])} EUR in 2026", "CEIL"))
    # Section 2 prose.
    out.append((f"({f3_median(t, 'DA', 'coverage_q50') * 100:.0f} % of outcomes fall below it, "
                f"calibration error {f3_median(t, 'DA', 'calibration_error'):.3f})", "F3 calib DA"))
    cal = sorted(t.loc[(s, "ID-0.5h"), "calibration_error"] for s in SEEDS)
    out.append((f"calibration error is {cal[0]:.4f} to {cal[-1]:.4f}", "F3 calib ID-0.5h"))
    out.append((f"bias {t.loc[(F2, 'DA'), 'bias']:+.2f} MW", "F2 bias test"))
    out.append((f"in late 2025 ({v.loc[(F2, 'DA'), 'bias']:.2f} MW)", "F2 bias val"))
    out.append((f"ran {-t.loc[(F4, 'DA'), 'bias']:.2f} MW under the output", "F4 bias test"))
    out.append((f"TSO forecast at {num(pv.loc[(F4, B0), 'net_revenue'])} EUR and climatology at "
                f"{num(pv.loc[(F0, B0), 'net_revenue'])}", "B0 validation"))
    out.append((f"({num(liquidity_gain('validation', F1, B1, 0.0), sign=True)} EUR in validation, "
                f"{num(liquidity_gain('test', F1, B1, 0.0), sign=True)} in 2026)", "F1 B1 at zero"))
    out.append((f"it loses {num(-liquidity_gain('test', F4, B3, 3.0))} EUR against B0 in 2026 "
                f"at 3 EUR/MWh", "F4 B3 at 3"))
    return out


@pytest.mark.parametrize("text,source", claims(), ids=[c[1] for c in claims()])
def test_quoted_number_is_the_csv_value(text, source):
    assert text in flat(README), f"{source}: README should say {text!r}"


def test_every_number_in_the_key_results_is_checked():
    """Section 0 may print no number that the claims above or the facts below do not cover."""
    body = flat(section("0. Results"))
    covered = " ".join(t for t, _ in claims())
    # Numbers that are not results: method settings, model labels, the CI level, the
    # spreads and the impact charge quoted from section 1, and the share and ratio below.
    allowed = {"0", "1", "2", "3", "4", "90", "0.5", "0.02", "40", "2024", "2025", "2026",
               "+1.0", "-0.4", "-0.7"}
    found = re.findall(r"(?<![\w.])[+-]?\d[\d,]*(?:\.\d+)?", body)
    loose = [n for n in found if n.strip(",") not in allowed and n.strip(",") not in covered]
    assert not loose, f"numbers in README section 0 that no test checks: {loose}"


# ------------------------------------------------------------------ claims about the tables


def test_spearman_figures_are_the_per_seed_csvs():
    body = flat(section("0. Results"))
    t = csv("test", "quality_vs_value_by_seed")
    assert (t.loc[t["policy"] == B0, "spearman_skill_vs_eur"] == 1.0).all()
    assert "(Spearman +1.0 with every LightGBM seed)" in body
    v = csv("validation", "quality_vs_value_by_seed").set_index(["policy", "f3_seed"])
    assert v.loc[(B0, 0), "spearman_skill_vs_eur"] == -0.4
    assert v.loc[(B0, 1), "spearman_skill_vs_eur"] == v.loc[(B0, 2), "spearman_skill_vs_eur"] == -0.7
    assert "(-0.4 with LightGBM's first seed, -0.7 with the other two)" in body


def test_day_ahead_ranking_is_the_same_in_both_windows():
    for w in WINDOWS:
        df = fbs(w)
        f3 = f3_median(df, "DA", "pinball")
        pin = {r: df.loc[(r, "DA"), "pinball"] for r in (F0, F1, F2, F4)}
        assert pin[F4] < f3 < pin[F2] < min(pin[F0], pin[F1]), w
    # Half an hour before delivery the linear model passes LightGBM in validation only.
    v, t = fbs("validation"), fbs("test")
    assert v.loc[(F2, "ID-0.5h"), "pinball"] < f3_median(v, "ID-0.5h", "pinball")
    assert t.loc[(F2, "ID-0.5h"), "pinball"] > f3_median(t, "ID-0.5h", "pinball")


def test_the_euro_ranking_claims_hold():
    p, pv = pol("test"), pol("validation")
    order = [F4, *SEEDS, F2, F0, F1]
    # 2026: TSO first, then LightGBM, linear, climatology, persistence.
    test_eur = [p.loc[(r, B0), "net_revenue"] for r in (F4, max(SEEDS, key=lambda s: p.loc[(s, B0), "net_revenue"]), F2, F0, F1)]
    assert test_eur == sorted(test_eur, reverse=True)
    # Late 2025: climatology earned most and the TSO forecast least.
    val = {r: pv.loc[(r, B0), "net_revenue"] for r in order}
    assert max(val, key=val.get) == F0 and min(val, key=val.get) == F4


def test_no_day_ahead_gain_interval_excludes_zero():
    for w in WINDOWS:
        vof = csv(w, "value_of_forecast")
        b0 = vof[vof["policy"] == B0]
        assert ((b0["ci90_low"] < 0) & (b0["ci90_high"] > 0)).all(), w
    v = csv("validation", "value_of_forecast")
    assert (v.loc[v["policy"] == B0, "gain_vs_F0_eur"] < 0).all()


def test_tso_errors_align_most_strongly_with_the_spread_in_both_windows():
    for w in WINDOWS:
        ea = csv(w, "error_alignment").set_index("rung")["corr_error_spread"]
        assert ea.idxmin() == F4, w


def test_climatology_imbalance_share_and_ratio():
    """'about 40 % of what the portfolio produced and nearly five times the TSO forecast's'."""
    p = pol("test")
    produced = p.loc[(F0, B0), "net_revenue"] / p.loc[(F0, B0), "eur_per_mwh"]
    share = p.loc[(F0, B0), "imbalance_mwh"] / produced
    assert 0.38 <= share <= 0.42
    ratio = p.loc[(F0, B0), "imbalance_mwh"] / p.loc[(F4, B0), "imbalance_mwh"]
    assert 4.5 <= ratio < 5.0
    assert "about 40 % of what the portfolio produced and nearly five times" in flat(README)


def test_following_every_revision_loses_from_half_a_euro():
    for w in WINDOWS:
        q = csv(w, "liquidity")
        for r in (F1, F2, F4, *SEEDS):
            for s in q.loc[q["half_spread_eur_mwh"] >= 0.5, "half_spread_eur_mwh"].unique():
                assert liquidity_gain(w, r, B1, s) < 0, (w, r, s)
