# Where these tables come from

Every CSV in this folder was written by `python -m hybrid.cli report` (`src/hybrid/report.py`)
on 18 December 2026, all from one commit, `a532e2c`, on the branch
`auto/2026-12-18-p02-forecast`, which was not pushed when the tables were written: the driver
ran with `--no-remote-check`, so the commit is reachable only once that branch is pushed. No
CSV was edited by hand. For each experiment, `run_meta.csv` records the commit it ran from
(`git_commit`) and that the working tree had no uncommitted changes outside this folder
(`git_dirty` is False).

This run reproduced every table of the run of 10 December 2026 (commit `5f0062a`) cell for
cell, apart from its timing columns, on the same cached responses, and added the two tables
of B3 on a day-ahead price forecast. The run of 10 December reproduced the run of 27
November 2026 in the same way and added B3's tables for seeds 1 and 2.

The run of 27 November replaced the tables of 31 October and 1 November 2026 and added the ten
aFRR tables. It read fresh Energy-Charts responses, and three of the frames it loaded hash
differently from the earlier run: `load_year(2024, days=None, dt=0.25)`, `load_year(2025, days=30, dt=0.25)` and
`load_year(2025, days=None, dt=0.25)`. Energy-Charts had revised its data in between: in the
section `capacity_mw`, the Solar DC fleet moved in 21 of the 24 months of 2024 and 2025, by at
most 41 MW, and the onshore wind fleet in 4 months, by at most 9 MW. The code that loads the
frames was refactored in between as well (`507959a`: total solar now comes through
`datakit.total_power`, from the same endpoint and cache file). The earlier responses were not
kept, so this run cannot show what each change did on its own. Together they moved no result
of magnitude 1 or more by more than 0.14 %, and B3's share of the gain from B1 to B2 is
unchanged at the precision the README prints.

## How the set was run

The publish set is `PUBLISH_SET` in `src/hybrid/report.py`. `scripts/publish_p02.py` ran
it in fifteen parts side by side, each with `--only`. They ran from the
repository root, with the project's `src` folder and `datakit` first on `PYTHONPATH`, so that
Python imported the `hybrid` package of the checkout being recorded, and they wrote into a
staging folder outside the clone:

```bash
python -m hybrid.cli report --only afrr_2025-07-01_30d --reports-dir staged_reports
python -m hybrid.cli report --only price_forecast_2025-01-01_30d --reports-dir staged_reports
python -m hybrid.cli report --only price_forecast_2025-07-01_30d --reports-dir staged_reports
python -m hybrid.cli report --only afrr_2024-07-01_30d --reports-dir staged_reports
python -m hybrid.cli report --only afrr_2024-01-01_30d --reports-dir staged_reports
python -m hybrid.cli report --only afrr_2025-01-01_30d --reports-dir staged_reports
python -m hybrid.cli report --only negprice_2025 decompose_2025 decompose_2024_conn-30 b3_ablation_synthetic_demo --reports-dir staged_reports
python -m hybrid.cli report --only sizing_2025 afrr_2025_fast --reports-dir staged_reports
python -m hybrid.cli report --only sizing_2024 afrr_2025_fast_basis-marginal --reports-dir staged_reports
python -m hybrid.cli report --only afrr_2024_fast_up-hours-1 afrr_2025_fast_basis-average --reports-dir staged_reports
python -m hybrid.cli report --only afrr_2025_fast_up-hours-1 ladder_2025-01-01_30d_seed-1 --reports-dir staged_reports
python -m hybrid.cli report --only afrr_2024_fast ladder_2025-01-01_30d_seed-2 --reports-dir staged_reports
python -m hybrid.cli report --only ladder_2025-07-01_30d ladder_2025-07-01_30d_seed-1 --reports-dir staged_reports
python -m hybrid.cli report --only ladder_2025-01-01_30d ladder_2025-07-01_30d_seed-2 --reports-dir staged_reports
python -m hybrid.cli report --only negprice_2024 decompose_2024 decompose_2025_conn-30 --reports-dir staged_reports
```

Each experiment writes its own table and replaces only its own rows in `window_stats.csv` and
`run_meta.csv`, so the fifteen parts add up to the whole set. `run_meta.csv` keeps each
experiment's command (`command`) and the part it ran in (`argv`). Before the run, the script
checked the clone, the versions, the machine and every input, and every Energy-Charts frame
hashed as `run_meta.csv` recorded it. After the run, every committed table reproduced cell
for cell apart from its timing columns, so the script installed the tables and committed
them. The run of 27 November used `--fresh-inputs`, which stages the tables without
installing them; they were installed after a cell-by-cell comparison with the earlier ones. To rerun the whole set in one process, run `python -m hybrid.cli report`; the wall
times in `run_meta.csv` add up to about 98 minutes.

Software: Python 3.12.9, numpy 2.5.4, pandas 3.1.0, PuLP 3.3.0 and the CBC binary that PuLP
ships (section `environment` of `run_meta.csv`), with pyarrow 26.0.0 installed beside pandas,
and LightGBM 4.7.0 for the price forecast.
The machine was a laptop with an Intel Core i7-14650HX (24 logical CPUs, Windows 11), and the
fifteen parts took 12 minutes on it. They shared its cores, so the wall times in `run_meta.csv`
and B3's solve times in the ladder tables show the order of magnitude, not a benchmark.

## Windows

| Experiments | Window, in Berlin time | Steps of 15 minutes |
|---|---|---:|
| sizing, negprice, decompose | the calendar year 2024, and the calendar year 2025 | 35,136 and 35,040 |
| ladder (B0 to B3), with B3 on seeds 0, 1 and 2 | 30 days from 1 January 2025, and 30 days from 1 July 2025 | 2,880 each |
| afrr fast (B0 to B2) | the calendar year 2024, and the calendar year 2025 | 35,136 and 35,040 |
| afrr (B0 to B3) | 30 days from 1 January and from 1 July, in 2024 and in 2025 | 2,880 each |
| price-forecast (B0 to B3, B3 on each rung of the price forecast) | 30 days from 1 January 2025, and 30 days from 1 July 2025 | 2,880 each |
| b3-ablation | the three synthetic days of the portfolio showcase (`showcase.py`, demo_05) | 288 |

The ladder experiments also read 2024. B3's price-forecast error is sized on the standard
deviation of the 2024 day-ahead price. B3 plans each month on the realised premium rate of the
month before, so the January window plans on December 2024's. Every rung is settled on the
realised annual market value of 2025. The aFRR experiments on the two 2024 windows also read
2023 (section `input_sha256` of `run_meta.csv`).

## Data and licences

The real inputs come from the Energy-Charts API of Fraunhofer ISE
(<https://api.energy-charts.info>), read through the repository's `datakit`, and for the aFRR
tables also from regelleistung.net:

- `public_power` (country `de`): onshore wind feed-in, the numerator of the wind factor; and
  public solar feed-in, the PV weight of the market-value proxy.
- `total_power` (country `de`): solar generation including self-consumption, the numerator of
  the PV factor.
- `installed_power` (monthly): the onshore wind and Solar DC fleet of each month, the
  denominators of both factors.
- `price` (bidding zone `DE-LU`): the day-ahead price.
- aFRR capacity results, for the `afrr_*` tables only: the TSOs' yearly result overview of the
  aFRR capacity market for 2024 and 2025
  (`RESULT_OVERVIEW_CAPACITY_MARKET_aFRR_<year>-01-01_<year>-12-31.xlsx` on
  <https://www.regelleistung.net>), read by `src/hybrid/afrr_data.py`, which refuses a file
  whose SHA-256 is not the one it pins (`PINNED_SHA256`).

Licence of the Energy-Charts data: CC BY 4.0 (<https://creativecommons.org/licenses/by/4.0/>).
Credit the generation and capacity data to Energy-Charts (Fraunhofer ISE). Credit the prices to
"Bundesnetzagentur | SMARD.de", as the Energy-Charts price payload does. The tables are derived
from these data, so reuse them with the same credits. regelleistung.net publishes its files
without a licence, and its FAQ allows their use without permission; they are not redistributed
here.

Section `source_url` of `run_meta.csv` names every Energy-Charts request, and section
`afrr_source` each regelleistung.net file. The Energy-Charts responses were fetched on
27 November 2026 at about 17:15 UTC, and the two regelleistung.net files at 17:17 UTC. Both
are kept in `datakit/cache/`, which is not committed.

## Inputs that are synthetic or assumed

- The plant. It is not a real site: 50 MW of onshore wind and 30 MWp of PV, a 20 MW / 40 MWh
  battery and a 60 MW connection. sizing sweeps the connection over 20, 25, 30, 40 and 60 MW.
  decompose runs the connection as built (60 MW, or 30 MW in the `_conn-30` tables) and a
  200 MW connection that never binds.
- The capacity factors. National onshore wind and solar generation, divided by the national
  fleet of the same month. The monthly fleet figure reads as the fleet at the month's end.
  National factors are far smoother than a single site, and they understate what a new plant
  produces.
- The market values. A proxy: the day-ahead price weighted by national feed-in, following
  EEG 2023 Anlage 1, through capacity factors, so an annual value weighs the months slightly
  differently from their feed-in. The TSOs publish the values the premium is settled on, and this project
  does not load them. Section `market_value_proxy_eur_mwh` of `run_meta.csv` holds the proxy by
  technology, month and year.
- The applicable values. 73.5 EUR/MWh for wind and 68.0 EUR/MWh for PV, the Bundesnetzagentur's
  ceilings for the 2025 tenders, not an award. Wind's ceiling was the same in 2024; PV's was
  73.7 EUR/MWh. The older vintage in negprice, at 95.0 and 90.0 EUR/MWh, is a sensitivity.
- B3's forecasts. The true series plus AR(1) noise with a step-to-step correlation of 0.8,
  seeded with 0, and with 1 and 2 in the ladder tables named `_seed-1` and `_seed-2`. In the
  ladder tables the error is 15 % of wind and PV, and for the price 15 %
  of the 2024 day-ahead price's standard deviation; the ablation runs 0 and 15 %.
- The day-ahead price forecast of the `price_forecast_*` tables. Issued at 12:00 Berlin time
  the day before each delivery day (`src/hybrid/price_forecast.py`), from Energy-Charts'
  day-ahead prices and the TSO day-ahead forecasts of load, onshore and offshore wind and
  solar it serves at `public_power_forecast?country=de&production_type=...&forecast_type=day-ahead`,
  for 2024 and 2025, under CC BY 4.0. Energy-Charts gives no publication time; the README
  (section 0.4) lists the regulation's deadline for each input and which ones are known at
  the gate. The hash of the hourly frame they make is in `input_sha256` as
  `price_forecast.load_inputs([2024, 2025])`. B3's wind and PV forecasts stay the synthetic
  ones of seed 0 there.
- reBAP. A synthetic series that settles nothing: no rung commits a schedule, so
  `imbalance_cost_eur` is 0 in every row.
- `b3_ablation_synthetic_demo.csv`. Every input is synthetic (`src/hybrid/synthetic.py`): three
  days of wind, PV and price shapes, a 40 MW connection, B3 on a 12-hour horizon and a fixed
  premium of 8 EUR/MWh.

Only the `afrr_*` tables include aFRR, and of it only the capacity market; the file table below
says what each of them holds. No table includes intraday trading or a redispatch order, and
grid charging is off.

## Files

| File | Rows | One row holds |
|---|---:|---|
| `sizing_2024.csv`, `sizing_2025.csv` | 20 each | one rung (B0, B1, B2, B2 no battery) at one connection, with the battery's value and the value of curtailing at low prices at that connection |
| `negprice_2024.csv`, `negprice_2025.csv` | 30 each | one rung (B0, B1, B2) of one vintage under one negative-price rule of that year, with the premium that a plant exporting all of its generation would be paid per technology under that rule, as the law pays it, beside the blended rate every rung is settled on |
| `negprice_2024_premium.csv`, `negprice_2025_premium.csv` | 13 each | one vintage and period: market value, premium and the plant's rate, for the recent vintage by year and the older one by month |
| `decompose_2024.csv`, `decompose_2025.csv` | 8 each | one rung (B0, B1, B2, B2 no battery) at the 60 MW connection or at 200 MW, with the battery's value, the value of curtailing at low prices and the connection limit's effect on the battery's value |
| `decompose_2024_conn-30.csv`, `decompose_2025_conn-30.csv` | 8 each | the same, with a 30 MW connection as built |
| `ladder_2025-01-01_30d.csv`, `ladder_2025-07-01_30d.csv` | 4 each | one rung, B0 to B3; B3's row adds its solve times, the scale of its price error and the premium it planned on |
| `b3_ablation_synthetic_demo.csv` | 16 | one rung, B0 to B3, in one of four B3 cases (forecast error 0 or 15 %, terminal value off or on), with B3's share of the headroom from B1 to B2 |
| `afrr_2024_fast.csv`, `afrr_2025_fast.csv` | 18 each | one rung (B0, B1, B2) at one connection (20, 30 or 60 MW) without aFRR capacity or with it, B2 paid its accepted bids and keeping 4 hours of energy for its positive reserve, with the window's aFRR capacity prices and B2's aFRR value at that connection |
| `afrr_2024_fast_up-hours-1.csv`, `afrr_2025_fast_up-hours-1.csv` | 18 each | the same, keeping 1 hour of energy for positive reserve |
| `afrr_2025_fast_basis-average.csv`, `afrr_2025_fast_basis-marginal.csv` | 18 each | the same as `afrr_2025_fast.csv`, with B2 paid the realised German average or marginal capacity price instead of its bids |
| `afrr_2025-01-01_30d.csv`, `afrr_2025-07-01_30d.csv`, `afrr_2024-01-01_30d.csv`, `afrr_2024-07-01_30d.csv` | 24 each | one rung, B0 to B3, at one connection without aFRR capacity or with it; B3 bids each product at the German average price it cleared at the day before and is paid its accepted bids, and its rows add its aFRR value and its share of B2's |
| `ladder_2025-01-01_30d_seed-1.csv`, `ladder_2025-01-01_30d_seed-2.csv`, `ladder_2025-07-01_30d_seed-1.csv`, `ladder_2025-07-01_30d_seed-2.csv` | 4 each | the same as the two ladder tables, with B3's forecast errors drawn from seed 1 or 2 instead of 0 |
| `price_forecast_2025-01-01_30d.csv`, `price_forecast_2025-07-01_30d.csv` | 20 each | one rung, B0 to B3, with B3 planning on one rung of the day-ahead price forecast (`price_forecast`; `known_at_gate` says whether all its inputs are published by 12:00 the day before), with that forecast's errors on the window's delivery hours (`forecast_*`, `negative_hours*`), the hours it was fitted on (`training_*`) and B3's share of the headroom from B1 to B2 (`recovery`) |
| `window_stats.csv` | 7 | one window: its dates, mean price, quarter-hours with a negative price and below the marketing fee, peak generation, largest combined capacity factor, and whether the connection binds (60 MW on Energy-Charts data, 40 MW in the demo) |
| `run_meta.csv` | 2,483 | one fact about one experiment: its command, start, wall time, commit, versions, input hashes, source URLs, the monthly capacity its factors were divided by, and the market-value proxy |

Every result row also carries each settlement term (EUR columns end in `_eur`, energy columns in
`_mwh`), its window, the premium it was settled on and the settings it ran with: `plant_*`,
`market_*`, and `b3_*` where B3 ran. `ladder_tolerance_eur` is how far two rungs may differ by
the solver's rounding alone.

## Checking for upstream data drift

datakit keeps each Energy-Charts response forever, so a rerun on the same machine reads the
same bytes. Energy-Charts can revise its data, so a rerun from fresh downloads may read others.
Three sections of `run_meta.csv` tell the two cases apart:

- `input_sha256`: the SHA-256 of each frame an experiment loaded, labelled by the call, for
  example `load_year(2024, days=None, dt=0.25)`. It covers the timestamps and every column
  (`wind_cf`, `pv_cf`, `pv_feed_in_cf`, `price_eur_mwh`), hashed by
  `hybrid.provenance.frame_sha256`, which does not depend on how pandas prints numbers.
- `capacity_mw`: the onshore wind and Solar DC fleet that each month's factors were divided by.
- `market_value_proxy_eur_mwh`: the proxy by technology, month and year.

To check whether Energy-Charts' data has changed:

1. Check out the commit that `git_commit` names, and install the project with
   `pip install -e projects/02-utility-hybrid-plant-dispatch`.
2. Move `datakit/cache/` aside, so that datakit downloads every response again.
3. Hash a fresh frame and compare it with the `input_sha256` row of the same label:

   ```bash
   python -c "from hybrid.data import load_year; from hybrid.provenance import frame_sha256; print(frame_sha256(load_year(2024)))"
   ```

   `load_year(2025)` gives the row `load_year(2025, days=None, dt=0.25)`, and
   `load_year(2025, 30)` the row `load_year(2025, days=30, dt=0.25)`.

Equal hashes mean equal inputs. A table that then differs in a rerun differs because of the code
or the environment: compare `git_commit` and the `environment` rows. At the recorded commit and
versions, a different hash means the data changed. Rerun the set with
`python -m hybrid.cli report`, then `git diff` the `capacity_mw` and
`market_value_proxy_eur_mwh` rows of `run_meta.csv` to see which months moved. A change to
`load_year` also changes the hash, which is why the check starts from the recorded commit.
