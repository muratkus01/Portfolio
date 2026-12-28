# ⚡ AI for Renewable Energy Systems: Applied Research Portfolio

> Three projects on German power markets: **battery dispatch optimisation** (LP and MILP, rolling-horizon MPC), **probabilistic forecasting** with a validated LightGBM quantile model, and the **market rules** that set the prices (EEG, §41a EnWG, reBAP, aFRR). Every result is read from a committed table and checked by a test.

**In one minute** · [Deutsche Kurzfassung](README.de.md)

- **[01 · Home PV and battery, 15-minute control](projects/01-prosumer-pv-bess-mpc-rl/).** A rolling MPC that uses only what a home system knows when it decides captures **89.4 %** of the perfect-foresight gain over a rule-based controller, on a measured household over 20.5 months out of sample. A reinforcement learning agent (SAC) is benchmarked against it.
- **[02 · Wind, PV and battery behind one grid connection](projects/02-utility-hybrid-plant-dispatch/).** Day-ahead dispatch under the EEG negative-price rule of each plant vintage, plus aFRR capacity for the battery priced on real auction results. Planning on a day-ahead price forecast known at gate closure, the rolling MPC recovers **19.5 to 34.3 %** (January 2025) and **64.0 to 71.0 %** (July 2025) of the perfect-foresight gain, depending on the forecast model. On synthetic price forecasts it recovers on average 94.4 % and 95.3 %, so the price forecast is where most of the value is lost. Its wind and PV forecasts are synthetic in both cases.
- **[03 · Forecast to bid](projects/03-probabilistic-forecast-to-bid/).** A LightGBM quantile forecast of wind and PV output, tested once on a frozen 2026 window, has a day-ahead pinball loss of **2.41 MW** against 7.29 MW for climatology, and is settled at real intraday and reBAP prices. The TSOs' published forecast is still better (1.56 MW); the project measures why better forecasts do not always earn more.
- **In progress: [04 · Grid battery from price forecast to euro](projects/04-battery-multi-market/).** Built so far, on the 2025 validation year: day-ahead price forecasts known at gate closure, bids that offer several schedules at once, aFRR capacity sold before the auction, and intraday trading after it. Selling aFRR capacity first adds 617,671 EUR to the 767,619 EUR a 10 MW battery earns day-ahead, if its storage management recharges it during a call, and 97,119 EUR if not; calls are not modelled. How the battery bids turned out to matter more than which forecast it uses, and intraday trading paid only until the auction began to trade quarter-hours in October 2025. Since then, bidding in quarter-hours adds more. Planning those trades on scenarios instead of one forecast helps only if the battery sees prices before it decides. The assumed cost of battery wear moves the result more than any forecast: at 15 instead of 3 EUR per MWh charged and discharged, the day-ahead revenue falls from 754,548 to 530,527 EUR. It ties Projects 02 and 03 together ([plan](docs/12-plan-projects-04-05.md)).
- **In progress: [05 · Industrial heating and cooling](projects/05-industrial-heating-cooling/).** Built so far: the measured loads of a dairy and the checks on them, models of chiller, heat pump and storage tank, and controllers compared on the prices of 2025. On a model site, a heat pump on the chiller's waste heat cuts the energy cost by 36 %. Planning its operation every hour saves another 5.2 %, and wrong load forecasts cost most of the rest. With a peak charge of 181 EUR per kW and year, a limit on the site's electricity saves more than the planning does. The published flow units turned out to be wrong, and a flow sensor in the wrong unit falsifies 72 % of the cooling energy without being noticed if the load is calculated from the same sensors. A published heat pump formula, tied to one nameplate number, predicts the electricity of 19 real screw chillers at other temperatures with a median error of 1.3 %.
- **What this shows:** optimisation models formulated, tested against a perfect-information bound and run on real German data; forecasting with an honest validation protocol; regulation turned into constraints. Python, PuLP with CBC, LightGBM, Gymnasium and Stable-Baselines3, pytest, GitHub Actions.
- **How it was built:** with an AI coding agent, under checks that every result must pass first; three errors those checks found are in [Working with an AI coding agent](docs/10-working-with-ai-agents.md).

[![Python 3.10+](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue.svg)](https://www.python.org/downloads/)
[![Live Showcase](https://img.shields.io/badge/Live_Showcase-GitHub_Pages-6c63ff.svg)](https://muratkus01.github.io/Portfolio/showcase.html)
[![Tests](https://github.com/muratkus01/Portfolio/actions/workflows/tests.yml/badge.svg)](https://github.com/muratkus01/Portfolio/actions/workflows/tests.yml)
[![Optimization](https://img.shields.io/badge/stack-PuLP%20%7C%20Gymnasium%20%7C%20Stable--Baselines3-orange.svg)](docs/05-tech-stack.md)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

**Author:** Murat Kus · Dipl.-Ing. Mechanical Engineering · M.Sc. Sustainable Energy Systems (FH Upper Austria) · B.Sc. Artificial Intelligence (JKU Linz) - In Progress  
**Domain:** Power System Economics, Energy Market Optimization, Sequential Decision-Making under Uncertainty  
**Focus Markets:** Germany (DE-LU bidding zone): EPEX SPOT Day-Ahead (SDAC), continuous Intraday (SIDC, at the ID AEP index), German **reBAP** Imbalance Settlement, and EEG direct marketing with the market premium. Balancing reserve: Project 02's battery sells aFRR capacity in the daily 4-hour products, positive and negative, against the published auction results from regelleistung.net, without activation (`python -m hybrid.cli afrr`, [section 0.6](projects/02-utility-hybrid-plant-dispatch/README.md#06-afrr-capacity-reserved-by-the-battery-rq5)). FCR and mFRR are not modelled.

---

## 🎯 60-Second Executive Quickstart

### 🌐 Interactive Web Showcase
Explore the three projects' results directly in your browser, with sensitivity sweeps for Projects 01 and 02 and one real 15-minute dispatch day of Project 01 (the page's interactive day is illustrative, not a model run):  
👉 **[muratkus01.github.io/Portfolio/showcase.html](https://muratkus01.github.io/Portfolio/showcase.html)**

### 💻 Local Execution
Run the terminal showcase. It reruns the Project 01 and 02 benchmark ladders on synthetic inputs and does not recompute Project 03, whose results are the committed CSVs in its `reports/` folder:

```bash
# Clone and install the three packages in editable mode
git clone https://github.com/muratkus01/Portfolio.git
cd Portfolio
pip install -e projects/01-prosumer-pv-bess-mpc-rl -e projects/02-utility-hybrid-plant-dispatch -e projects/03-probabilistic-forecast-to-bid

# Run the Master Showcase Runner
python showcase.py

# Run all unit tests across the portfolio
pytest -v
```

---

## 🚀 The Three Portfolio Projects

Each project is a fully structured Python package with clean modular `src/`, reproducible unit test suite in `tests/`, and CLI execution tools:

```mermaid
flowchart TB
    subgraph FOUND["Common Principles"]
        F1["Benchmark ladders: every method against simpler rungs and a perfect-information bound"]
        F2["15-minute settlement on DE-LU day-ahead prices in every project (through a dynamic tariff in 01), plus intraday (ID AEP) and reBAP in 03"]
        F3["German Regulatory Constraint Layer (§41a, §51, reBAP)"]
        F4["Issue-time forecasts with an information-set test in 01 and 03 (in 02, B3's price forecast is known at gate closure, its wind and PV forecasts are synthetic)"]
    end

    subgraph BTM["Behind the Meter"]
        P1["01 · Prosumer PV + BESS<br/>(15-min control, day-ahead dynamic tariff, §41a EnWG)"]
    end

    subgraph FTM["Front of the Meter"]
        P5["02 · Utility Hybrid Plant<br/>(Wind+PV+BESS Behind a Connection Cap, EEG §51)"]
        P6["03 · Forecast-to-Bid Pipeline<br/>(settled at real reBAP and ID AEP)"]
    end

    FOUND --> BTM
    FOUND --> FTM
```

---

### Project Breakdown & CLI Quickstarts

| # | Project Dossier | Core Method | Asset / Scale | Regulatory Framework | Quickstart Command |
|:---:|---|---|---|---|---|
| **01** | [**Prosumer PV+BESS Energy Management**](projects/01-prosumer-pv-bess-mpc-rl/) | Fast LP-MPC + Rescaled SAC RL | 8 kWp PV, 9.37 kWh BESS, 5.63 kW Inverter | §41a EnWG dynamic tariff. §14a EnWG modules and dimming and the §51 EEG negative-price rule are options in the code, off in every published run (`para_14a_module` and `negative_price_rule` are `"none"`) | `prosumer rolling-eval` |
| **02** | [**Utility Hybrid Wind+PV+BESS Plant**](projects/02-utility-hybrid-plant-dispatch/) | Benchmark ladder from B0 (no battery) to B3, an LP rolling MPC on synthetic forecasts or on a day-ahead price forecast known at gate closure; the negative-price rule of each EEG vintage (the whole run loses the premium once it reaches the vintage's threshold, and from 25 Feb 2025 every negative period does); the market premium per technology on proxy market values, paid as one blended plant rate, which understates what a rule removes. Stops at B3 by design | 50 MW onshore wind + 30 MWp PV + 20 MW / 40 MWh battery behind one 60 MW connection; national capacity factors, not a real site | EEG §51 negative-price rule by vintage, EEG 2023 market premium | `python -m hybrid.cli ladder --year 2025 --start 01-01 --days 30` |
| **03** | [**Probabilistic Forecast-to-Bid**](projects/03-probabilistic-forecast-to-bid/) | Quantile forecast ladder (climatology to LightGBM, TSO forecast as benchmark), settled at real day-ahead, intraday (ID AEP) and reBAP prices | 200 MW wind + 100 MW PV, fleet-shaped | German single-price reBAP | `python -m f2b.cli backtest --phase validation` |

Project 03's backtest needs the `[forecast]` extra (LightGBM, SciPy) and one `python -m f2b.cli build-data` run first. For its euro results, download reBAP and ID AEP by hand from netztransparenz.de into its `data/raw/netztransparenz/` folder before that run, because `build-data` reads them into the dataset ([its README](projects/03-probabilistic-forecast-to-bid/README.md), section 6).

**Scope decision, 2026-10-09.** The portfolio was narrowed from six projects to three, so that each
one can be defended in depth rather than listed. Pumped-storage multi-market dispatch, smart EV
charging under §14a EnWG, and cooperative energy sharing in renewable energy communities moved to
[`archive/`](archive/). They still build, and their 88 tests still run in CI. See
[`archive/README.md`](archive/README.md) for what each one established and why it was set aside.

---

## 🛡️ Invariants and the Bugs Found While Building

Every project checks structural physical, electrical, and market invariants, at runtime or in its tests. Each row lists the checks a project runs and the real defects found while building it, and says when a check did not find them. Most of these defects would otherwise have produced plausible but invalid results:

| Project | Invariant | Defects Found |
|:---:|---|---|
| **01** | B2 <= B3 in net cost (`run_ladder` raises, though the published rolling evaluation does not call it; the tests also check B2 <= B1); zero violations under random actions. B3 <= B1 is not checked, and Project 01 records a fixed-tariff week where B3 loses to B1 | Found while building, not by these checks. A terminal value that priced stored energy at the full retail import price made the MPC buy from the grid at every horizon end, to bank value it could never realise. The safety layer clipped 77 to 82 % of the original SAC agent's actions, but Project 01's ablation (`reports/rl_ablation_*`) shows that feasible action rescaling, which removes the clipping, makes no reliable difference on its own: the differential reward is what made the agent learn (median capture of the B1 to B2 gap from -7.3 % to +27.0 %), and rescaling adds about 5 points on top. |
| **02** | No rung beats perfect foresight (B2) on revenue before imbalance, beyond solver rounding (`run_ladder` raises); zero violations under random actions; regression tests against the statute and the settlement | Found in the rebuild, each now pinned by a test. The six-hour rule kept the premium for the first 23 quarter-hours of a negative-price run, where §51 removes it for the whole run; a test had pinned the wrong rule, and that test, `test_six_hour_rule_removes_the_premium_for_the_whole_run`, now pins the statute's. Every battery rung started half full, so the battery sold energy it never bought and counted it as its value (`test_no_rung_earns_from_energy_it_never_bought`). B3 planned on a premium built from the mean of the window's prices, later ones included, and its price-forecast error was sized on their spread; it now plans on the previous month's realised rate, with the error sized on the previous year's prices (`test_later_prices_do_not_change_b3s_earlier_decisions`). Two defects were latent and moved no published number. Imbalance was never settled, because `run_ladder` dropped the schedule whenever reBAP was given (`test_a_deviation_from_the_committed_schedule_is_settled_at_rebap`); no rung commits a schedule yet, so imbalance is still 0 in every table. Grid imports were free: a stand-in rung that bought grid energy and sold it back beat B2 and tripped the ladder invariant (`test_grid_imports_are_paid_at_the_day_ahead_price`). One stopped valid runs: the invariant's absolute 1e-3 EUR tolerance tripped on solver rounding when B3 matched B2 under perfect forecasts; it is now 1e-6 of B2, at least 1e-3 EUR (`test_perfect_forecasts_do_not_trip_the_ladder_invariant`). Found before the rebuild: a market value derived from the plant's own export put B2 below B0, which the invariant, now on every rung, would have caught at once (`test_premium_rate_is_exogenous`); and B3 applied a curtailment planned on forecast generation to the true generation, discarding energy the connection could take (`test_rolling_mpc_beats_the_rule_based_baseline`). |
| **03** | Features unchanged when everything outside their information set is corrupted: the information-set test, which checks that the forecasts use no data from after their decision time; a look-ahead audit, which in the backtest can catch only a stage that decides after delivery, because every forecast is issued at its decision time by construction | The information-set test caught a PV feature that wrapped around to the end of the series on the first day. Found during the rebuild, each now with a regression test that fails when the bug is put back: day-ahead positions read forecasts issued after the 12:00 gate closure for every quarter-hour delivered after noon; the old audit only re-checked the store's own guard, so it could not fail (a test now shows the new one catches a stage that reads late forecasts); and the old model set the intraday price equal to the day-ahead price. |

The archived projects ([`archive/README.md`](archive/README.md)) carry the number of their folder, prefixed with A:

| Archived | Invariant | What It Caught |
|:---:|---|---|
| **A2** · pumped storage | Zero violations; B2 >= B3 >= B1; symmetrical reservation | Reservoir bounds overrode ramp limits during overtopping (resolved by modeling spill). Continuous LP permitted fractional concurrent turbining and pumping to slip past ramp limits (resolved by binary mode mutual exclusion). Capacity sold in aFRR auctions was omitted from heuristics, letting baselines trade through reserved headroom. |
| **A3** · EV charging | Zero missed declared departures | Per-connector feasibility checks failed to detect collective contention: the price-aware policy missed 108 departures until the Earliest Deadline First (EDF) aggregate floor was implemented. Truncating boundary arrivals at horizon termination falsely scored uncompleted visits as misses (resolved via right-censoring). |
| **A4** · energy sharing | Core non-emptiness & individual rationality | Coalition value formulation previously mixed retail import savings with operator feed-in revenue; correcting the cooperative surplus proved cooperation remains viable up to a 0.110 EUR/kWh network charge. |

---

## 📐 Methodological Spine: Benchmark Ladders

Every method is measured against simpler rungs on the same data and against a perfect-information bound. Projects 01 and 02 climb a controller ladder:

| Rung | Controller | Purpose & Criterion |
|:---:|---|---|
| **B0** | No Battery | The same site without storage: PV only in Project 01; in Project 02 the same generation, curtailed only when it must be. Neither project replays historical operation. |
| **B1** | Rule-Based Expert Baseline | Industry-standard heuristic (e.g. greedy self-consumption, threshold shaving). |
| **B2** | Perfect-Foresight Optimization | Theoretical performance ceiling over the entire simulation horizon. |
| **B3** | Rolling-Horizon MPC | **The classical benchmark** under imperfect lookahead. Deployable in Project 01, where it plans only on what a home system knows when it decides. In Project 02 its main ladder plans on synthetic forecasts and knows the true negative-price mask, so that recovery is optimistic; on a day-ahead price forecast, with the mask from that forecast, it is much lower ([section 0.4](projects/02-utility-hybrid-plant-dispatch/README.md#b3-on-a-day-ahead-price-forecast)). |
| **RL** | Learned Policy (SAC, Project 01 only) | **Must beat B3 on out-of-sample data** to justify algorithmic deployment. |

Project 03 climbs a forecast ladder instead: climatology, persistence, linear quantile regression and LightGBM, with the forecast the transmission system operators publish as a benchmark. Every forecast is traded by the same policy rules (day-ahead only, intraday to the median, and a deadband rule whose band is tuned per forecast on the validation window) and compared with the perfect forecast.

---

## Operations

[`deploy/run_daily.py`](deploy/run_daily.py) turns Project 01's controller into a small daily job: a battery plan for the next delivery day, for the reference household (the thesis's PV, battery and inverter, the BDEW H0 standard load profile, PV in Munich).

| Step | What happens |
|---|---|
| Prices | Day-ahead DE-LU from Energy-Charts through `datakit`, asked for after 13:00 German time |
| PV and load | Open-Meteo forecast through Project 01's PV model; standard load profile |
| Plan | The LP window of the B3 controller over the delivery day, with its monthly terminal value, solved with HiGHS, or with CBC through `--solver cbc` |
| Record | Plan and run data (status, solve time, input hash) in SQLite, one JSON line per run in a log |
| Abort | Missing or constant prices, or an incomplete weather forecast: no plan, the reason is recorded, exit code 2 |

```bash
python deploy/run_daily.py --date 2026-03-10    # a given day; output in deploy/out/
python deploy/run_daily.py                      # tomorrow

docker build -f deploy/Dockerfile -t daily-schedule .
docker run --rm -v "$PWD/deploy/out:/app/deploy/out" daily-schedule --date 2026-03-10
```

Run it locally after installing Project 01 with its data extra (`pip install -e "projects/01-prosumer-pv-bess-mpc-rl[data]"`). The workflow [`daily-schedule.yml`](.github/workflows/daily-schedule.yml) builds the image, runs it and uploads the database and log as an artifact of the run. It starts by hand; its daily trigger is commented out.

What it is not: no device is connected, so the plan starts from an assumed state of charge (`--soc0`) and is not re-planned during the day. On the two clock-change days the plan has 92 or 100 quarter-hours instead of 96.

---

## 📂 Repository Structure

```
Portfolio/
├── pyproject.toml                     ← Global multi-project test runner configuration
├── showcase.py                        ← Master terminal showcase dashboard
├── README.md                          ← You are here
├── HANDOFF.md                         ← Durable session state & dual-assistant memory
├── CLAUDE.md                          ← Assistant instructions & quickstart guide
├── datakit/                           ← Shared market data loaders & spot price connectors
├── deploy/                            ← Daily schedule run: script and Dockerfile
├── docs/                              ← Energy market primers, regulatory guides & math
├── projects/                          ← The three active projects, and Projects 04 and 05 in progress (843 tests)
│   ├── 01-prosumer-pv-bess-mpc-rl/    ← Package: prosumer (220 tests; data tests skip without the gitignored data)
│   ├── 02-utility-hybrid-plant-dispatch/ ← Package: hybrid (327 tests)
│   ├── 03-probabilistic-forecast-to-bid/ ← Package: f2b (103 tests)
│   ├── 04-battery-multi-market/       ← Package: bessbid (114 tests), in progress
│   └── 05-industrial-heating-cooling/ ← Package: heatcool (79 tests), in progress
└── archive/                           ← Set aside 2026-10-09, still tested (88 tests)
    ├── 02-pumped-storage-rl-multimarket/ ← Package: psw (27 tests)
    ├── 03-smart-ev-charging-14a/      ← Package: evc (20 tests)
    └── 04-energy-sharing-rec/         ← Package: rec (41 tests)
```

Test counts as `pytest --collect-only` gave them on 2026-12-28: 957 in all, 26 of them in the root `tests/` folder. Started without the gitignored data and with network access, the full suite gave 920 passed and 37 skipped, all 37 of them Project 01's data tests. Project 01's tests download two public inputs from GitHub when they are missing: the BDEW H0 table and the thesis input year. CI installs Project 03's forecast extra, so it runs the LightGBM test as well.

---

## 📜 Citation & License

This project is licensed under the [MIT License](LICENSE).  
If you use this portfolio or its formulations in academic research, please cite using [CITATION.cff](CITATION.cff).
