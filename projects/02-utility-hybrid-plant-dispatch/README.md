# Project 02 · Utility-Scale Hybrid Wind + PV + Battery Plant Dispatch

**Dispatch of a co-located wind, PV and battery plant behind one grid connection in Germany,
under EEG direct marketing and the negative-price rule of each plant vintage. Evaluated on a
benchmark ladder from B0 (no battery) to B3 (rolling MPC), whose optimisers are linear
programs solved with PuLP and CBC (with aFRR, B3's bidding plan is mixed-integer), on
Energy-Charts data for the calendar years 2024 and 2025.**

| | |
|---|---|
| **Status** | Ladder B0 to B3 implemented and evaluated, with and without aFRR capacity; the project stops at B3, on purpose (below). 327 tests, all offline |
| **Method** | B0 no battery · B1 rule-based storage · B2 perfect-foresight LP · B3 rolling LP-MPC on synthetic forecasts, and on a day-ahead price forecast issued at noon the day before |
| **Asset** | 50 MW onshore wind + 30 MWp PV + a 20 MW / 40 MWh battery behind a 60 MW connection; not a real site |
| **Markets** | Day-ahead price and the EEG market premium, computed per technology and paid as one blended plant rate. Not modelled: intraday trading, a day-ahead schedule settled at reBAP, redispatch. aFRR capacity reserved by the battery (0.6), without activation |
| **Data** | National wind and solar generation, installed capacity and day-ahead prices from Energy-Charts (CC BY 4.0); aFRR capacity results from regelleistung.net |
| **Resolution** | 15 min |

> **Project 02 stops at B3, on purpose.** A learned policy is worth training where a rolling
> MPC cannot keep up with the problem, and this model does not pose such a problem yet. Each
> reason can be checked in the code and the tables:
>
> 1. **No rung commits a day-ahead schedule.** `market.settle` prices a deviation from a
>    committed schedule at reBAP, and `baselines.run_ladder` accepts a `schedule`, but no rung
>    produces one and no command passes one. So `imbalance_cost_eur` is 0 in every row of
>    every table.
> 2. **No redispatch.** `market.redispatch_series` exists, but no command calls it or passes
>    an export cap, and `tables.INERT_SETTINGS` names its settings as unused.
> 3. **The connection does not bind on national profiles.** At the plant's 60 MW,
>    `steps_over_connection` is 0 in every Energy-Charts window of
>    [`window_stats.csv`](reports/window_stats.csv). A choice between curtailing and storing
>    that the connection forces appears only where the sizing sweep narrows it; at 60 MW,
>    storing competes with curtailing only at negative prices.
> 4. **The premium is deterministic.** The settled premium is a fixed function of the
>    period's prices and national generation (`market.premium_table`). B3 plans on an
>    estimate of it, the previous month's realised rate against that month's market value
>    (`market.planning_rates`), although the plant is paid against the annual value. In July
>    2025 that estimate lies far above the settled rate (0.4). Narrowing that gap needs a
>    better estimate of the market value, a forecasting task, not a learned policy.
>
> Reinforcement learning is shown in [Project 01](../01-prosumer-pv-bess-mpc-rl/), on a
> household PV battery: a soft actor-critic agent reaches 32.4 % of the gain from B1 to B2
> (median of three seeds), against 89.4 % for its rolling MPC
> ([`rl_summary.csv`](../01-prosumer-pv-bess-mpc-rl/reports/rl_eval_H28/rl_summary.csv)).
> Here, RQ3/H3 and the RL work packages (WP8, WP9) are future work. They become worth doing
> once every rung commits a day-ahead schedule that is settled at reBAP.

## 0. Results

Every result in this section comes from a committed CSV in [`reports/`](reports/), and
`tests/test_readme_results.py` checks every table and key result below against them.
[`reports/SOURCE.md`](reports/SOURCE.md) says how the set was run, on which data and under
which licence.

### Key results

B2 knows prices and generation in advance, so its figures are upper bounds.

- **The battery's own value** (B2 minus B2 without a battery) rises with every step of
  connection size in both years: from 1,094,988 EUR at 20 MW to 1,240,765 EUR at 60 MW in
  2024, and from 1,298,352 to 1,462,920 EUR in 2025. Curtailing at low prices, which needs no
  battery, adds 124,551 to 139,330 EUR in 2024 and 138,338 to 150,338 EUR in 2025.
- **The 60 MW connection never binds** on national profiles, in either year. There, B1 earns
  exactly what B0 earns, and the connection limit changes the battery's value by 0. A 30 MW
  connection changes it by -32,376 EUR in 2024 and -37,754 EUR in 2025 (-2.7 % and -2.6 % of
  the battery's value at 30 MW). On these data the battery's value is arbitrage, storing
  energy that would be curtailed at negative prices included.
- **B3**, the rolling MPC, recovers on average 94.4 % (January 2025) and 95.3 % (July
  2025) of the gain from B1 to B2 over three draws of its forecast errors, from 94.1 % to
  94.8 % and from 94.3 % to 96.2 %; here that gain is the gain from B0 to B2. The
  figures are optimistic: B3 plans on synthetic forecasts, the truth with a 15 % AR(1) error
  in each of three random draws, it takes its negative-price mask from the true prices, and
  the connection never binds in either 30-day window. It plans on the previous month's realised premium, 0.00 and 27.34 EUR/MWh, and is
  settled on 1.48 and 8.74 EUR/MWh.
- **On a day-ahead price forecast** issued at noon the day before, from past prices, the TSO's
  load forecast and the calendar, with its negative-price mask from the forecast, B3 recovers
  19.5 % to 34.3 % of the gain from B1 to B2 in January 2025 and 64.0 % to 71.0 % in July
  2025 over the three rungs of the forecast ladder, against 94.1 % and 95.4 % on the
  synthetic forecast with the same generation errors. With the TSO's wind and PV forecast,
  which is published only after the gate, it recovers 59.8 % and 76.7 %; with the realised
  price as its forecast, 99.6 % and 99.7 %. The price forecast, not the generation forecast,
  is what costs B3 most of the gain.
- **Every tightening of the negative-price rule** lowers B0's revenue and raises the energy
  B2 chooses to curtail, for both vintages in both years. Under the rule of the newest
  plants, a counterfactual before 25 February 2025, B2 curtails 6,715 MWh in 2024 and
  8,154 MWh in 2025 at the default plant.
- **The blended premium rate understates what a rule removes.** Paid per technology, as the
  law pays, B0 at the default plant loses 144,001 EUR to that rule in 2024 and 128,693 EUR in
  2025; the blended rate, which every table settles on, takes 116,439 and 62,232 EUR.
- **aFRR capacity**, reserved by the battery without activation, adds to B2 580,417 to
  624,699 EUR in 2024 and 1,002,733 to 1,041,938 EUR in 2025 across the
  three connections, with four hours of energy behind positive reserve and on the bid prices.
  With one hour it adds 857,478 to 1,172,653 EUR and 1,293,245 to
  1,699,922 EUR, and then rises with the connection instead of falling.
- **B3's aFRR value** is from 52.9 % to 75.6 % of B2's over the four 30-day
  windows and three connections, on one draw of its forecast errors.
- **No row of any table** breaks a plant limit, settles any imbalance or buys grid energy:
  each is 0 in every row.

### Reproduce

```bash
pip install -e ".[dev,forecast]" && python -m pytest tests/ -q   # 327 tests, offline
python -m hybrid.cli report                     # every table below, in series: about 80 minutes
python -m hybrid.cli report --only sizing_2024  # one table, by the name of its CSV
```

`report` runs each command below and adds `--out reports/<table>.csv` to it. Beside the
tables it writes [`window_stats.csv`](reports/window_stats.csv) (per window: prices,
generation and whether the connection binds) and [`run_meta.csv`](reports/run_meta.csv) (per
table: commit, versions, input hashes, sources and wall time). The data come from
Energy-Charts through the repository's `datakit`, which caches every response; the aFRR
results files come from regelleistung.net into the same cache; no key is needed.

How each table is made (the commands `report` ran, as `run_meta.csv` records them):

| Table | Window, Berlin time | Command |
|---|---|---|
| [`sizing_2024.csv`](reports/sizing_2024.csv) | calendar year 2024 | `python -m hybrid.cli sizing --year 2024 --full-year` |
| [`sizing_2025.csv`](reports/sizing_2025.csv) | calendar year 2025 | `python -m hybrid.cli sizing --year 2025 --full-year` |
| [`decompose_2024.csv`](reports/decompose_2024.csv) | calendar year 2024 | `python -m hybrid.cli decompose --year 2024 --full-year` |
| [`decompose_2024_conn-30.csv`](reports/decompose_2024_conn-30.csv) | calendar year 2024 | `python -m hybrid.cli decompose --year 2024 --full-year --conn 30` |
| [`decompose_2025.csv`](reports/decompose_2025.csv) | calendar year 2025 | `python -m hybrid.cli decompose --year 2025 --full-year` |
| [`decompose_2025_conn-30.csv`](reports/decompose_2025_conn-30.csv) | calendar year 2025 | `python -m hybrid.cli decompose --year 2025 --full-year --conn 30` |
| [`negprice_2024.csv`](reports/negprice_2024.csv), [`negprice_2024_premium.csv`](reports/negprice_2024_premium.csv) | calendar year 2024 | `python -m hybrid.cli negprice --year 2024 --full-year` |
| [`negprice_2025.csv`](reports/negprice_2025.csv), [`negprice_2025_premium.csv`](reports/negprice_2025_premium.csv) | calendar year 2025 | `python -m hybrid.cli negprice --year 2025 --full-year` |
| [`ladder_2025-01-01_30d.csv`](reports/ladder_2025-01-01_30d.csv) | 1 to 30 January 2025 | `python -m hybrid.cli ladder --year 2025 --start 01-01 --days 30` |
| [`ladder_2025-07-01_30d.csv`](reports/ladder_2025-07-01_30d.csv) | 1 to 30 July 2025 | `python -m hybrid.cli ladder --year 2025 --start 07-01 --days 30` |
| [`b3_ablation_synthetic_demo.csv`](reports/b3_ablation_synthetic_demo.csv) | 3 synthetic days | `python -m hybrid.cli b3-ablation --synthetic-demo` |
| [`afrr_2024_fast.csv`](reports/afrr_2024_fast.csv) | calendar year 2024 | `python -m hybrid.cli afrr --year 2024 --full-year --fast` |
| [`afrr_2025_fast.csv`](reports/afrr_2025_fast.csv) | calendar year 2025 | `python -m hybrid.cli afrr --year 2025 --full-year --fast` |
| [`afrr_2024_fast_up-hours-1.csv`](reports/afrr_2024_fast_up-hours-1.csv) | calendar year 2024 | `python -m hybrid.cli afrr --year 2024 --full-year --fast --up-hours 1` |
| [`afrr_2025_fast_up-hours-1.csv`](reports/afrr_2025_fast_up-hours-1.csv) | calendar year 2025 | `python -m hybrid.cli afrr --year 2025 --full-year --fast --up-hours 1` |
| [`afrr_2025_fast_basis-average.csv`](reports/afrr_2025_fast_basis-average.csv) | calendar year 2025 | `python -m hybrid.cli afrr --year 2025 --full-year --fast --basis average` |
| [`afrr_2025_fast_basis-marginal.csv`](reports/afrr_2025_fast_basis-marginal.csv) | calendar year 2025 | `python -m hybrid.cli afrr --year 2025 --full-year --fast --basis marginal` |
| [`afrr_2025-01-01_30d.csv`](reports/afrr_2025-01-01_30d.csv) | 1 to 30 January 2025 | `python -m hybrid.cli afrr --year 2025 --start 01-01 --days 30` |
| [`afrr_2025-07-01_30d.csv`](reports/afrr_2025-07-01_30d.csv) | 1 to 30 July 2025 | `python -m hybrid.cli afrr --year 2025 --start 07-01 --days 30` |
| [`afrr_2024-01-01_30d.csv`](reports/afrr_2024-01-01_30d.csv) | 1 to 30 January 2024 | `python -m hybrid.cli afrr --year 2024 --start 01-01 --days 30` |
| [`afrr_2024-07-01_30d.csv`](reports/afrr_2024-07-01_30d.csv) | 1 to 30 July 2024 | `python -m hybrid.cli afrr --year 2024 --start 07-01 --days 30` |
| [`ladder_2025-01-01_30d_seed-1.csv`](reports/ladder_2025-01-01_30d_seed-1.csv) | 1 to 30 January 2025 | `python -m hybrid.cli ladder --year 2025 --start 01-01 --days 30 --seed 1` |
| [`ladder_2025-01-01_30d_seed-2.csv`](reports/ladder_2025-01-01_30d_seed-2.csv) | 1 to 30 January 2025 | `python -m hybrid.cli ladder --year 2025 --start 01-01 --days 30 --seed 2` |
| [`ladder_2025-07-01_30d_seed-1.csv`](reports/ladder_2025-07-01_30d_seed-1.csv) | 1 to 30 July 2025 | `python -m hybrid.cli ladder --year 2025 --start 07-01 --days 30 --seed 1` |
| [`ladder_2025-07-01_30d_seed-2.csv`](reports/ladder_2025-07-01_30d_seed-2.csv) | 1 to 30 July 2025 | `python -m hybrid.cli ladder --year 2025 --start 07-01 --days 30 --seed 2` |
| [`price_forecast_2025-01-01_30d.csv`](reports/price_forecast_2025-01-01_30d.csv) | 1 to 30 January 2025 | `python -m hybrid.cli price-forecast --year 2025 --start 01-01 --days 30` |
| [`price_forecast_2025-07-01_30d.csv`](reports/price_forecast_2025-07-01_30d.csv) | 1 to 30 July 2025 | `python -m hybrid.cli price-forecast --year 2025 --start 07-01 --days 30` |

A calendar year runs from midnight on 1 January to midnight on the next 1 January, Berlin
time. The ladder tables also read 2024: B3's price-forecast error is sized on the 2024
day-ahead price, and in the January window B3 plans on December 2024's premium.

### Windows

The plant has 80 MW installed (50 MW wind + 30 MWp PV) behind 60 MW; the synthetic days run
it behind 40 MW. The largest combined capacity factor is the peak generation over the 80 MW.
Quarter-hours are counted as such: from 1 October 2025 the day-ahead price is set per
quarter-hour, so the 2025 count is not four times a count of hours.

Windows of the tables ([`window_stats.csv`](reports/window_stats.csv)):

| Window, Berlin time | Quarter-hours | Mean day-ahead price EUR/MWh | Quarter-hours with a negative price | Peak generation MW | Largest combined capacity factor | Connection MW | Quarter-hours above the connection |
|---|---:|---:|---:|---:|---:|---:|---:|
| calendar year 2024 | 35,136 | 78.51 | 1,828 | 42.5 | 0.531 | 60 | 0 |
| calendar year 2025 | 35,040 | 89.32 | 2,299 | 38.3 | 0.479 | 60 | 0 |
| 1 to 30 January 2024 | 2,880 | 76.59 | 64 | 40.0 | 0.500 | 60 | 0 |
| 1 to 30 July 2024 | 2,880 | 67.31 | 324 | 28.5 | 0.356 | 60 | 0 |
| 1 to 30 January 2025 | 2,880 | 113.24 | 56 | 35.3 | 0.442 | 60 | 0 |
| 1 to 30 July 2025 | 2,880 | 87.87 | 48 | 25.4 | 0.318 | 60 | 0 |
| 3 synthetic days | 288 | 70.14 | 2 | 79.9 | 0.999 | 40 | 183 |

### 0.1 Connection size: the battery and curtailing at low prices (RQ2)

`sizing` sweeps the connection from 20 to 60 MW with the battery fixed. B0 has no battery and
curtails only what the connection forces. "B2 no battery" is B2 with the battery taken out:
perfect foresight that can only curtail. So B2 minus B0 splits into two parts that add up:
**the battery's own value** (B2 minus B2 no battery) and **curtailing at low prices** (B2 no
battery minus B0), which needs no battery. Every row runs the rule of the newest plants
(`new_2025`) and the default plant's annual premium (0.3).

Connection sweep, calendar year 2024 ([`sizing_2024.csv`](reports/sizing_2024.csv)):

| Connection MW | Overbuild | B0 EUR | B1 EUR | B2 EUR | The battery's own value EUR | Curtailing at low prices EUR | B0 forced curtailment MWh |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20 | 4.00 | 7,343,844 | 7,520,102 | 8,563,383 | 1,094,988 | 124,551 | 9,525 |
| 25 | 3.20 | 7,602,683 | 7,673,373 | 8,909,667 | 1,171,507 | 135,478 | 3,701 |
| 30 | 2.67 | 7,713,273 | 7,739,608 | 9,060,170 | 1,208,390 | 138,507 | 1,079 |
| 40 | 2.00 | 7,761,446 | 7,761,769 | 9,137,574 | 1,236,798 | 139,330 | 6 |
| 60 | 1.33 | 7,761,531 | 7,761,531 | 9,141,626 | 1,240,765 | 139,330 | 0 |

Connection sweep, calendar year 2025 ([`sizing_2025.csv`](reports/sizing_2025.csv)):

| Connection MW | Overbuild | B0 EUR | B1 EUR | B2 EUR | The battery's own value EUR | Curtailing at low prices EUR | B0 forced curtailment MWh |
|---|---:|---:|---:|---:|---:|---:|---:|
| 20 | 4.00 | 7,334,127 | 7,484,699 | 8,770,817 | 1,298,352 | 138,338 | 5,457 |
| 25 | 3.20 | 7,474,651 | 7,522,917 | 9,004,110 | 1,383,371 | 146,088 | 1,674 |
| 30 | 2.67 | 7,514,714 | 7,524,284 | 9,089,571 | 1,425,166 | 149,691 | 292 |
| 40 | 2.00 | 7,521,348 | 7,521,348 | 9,129,035 | 1,457,350 | 150,338 | 0 |
| 60 | 1.33 | 7,521,348 | 7,521,348 | 9,134,605 | 1,462,920 | 150,338 | 0 |

The battery's own value rises with every step of connection size in both years: a tight
connection holds back the battery's discharge along with the plant's export, and that costs
more than the spill it lets the battery store is worth (0.2). Where no generation exceeds the
connection, B1 earns exactly what B0 earns, because B1 only stores spill. The tables show
revenue, not an optimum: the project models no cost for the connection or the battery.

### 0.2 Where the battery's value comes from (RQ1)

`decompose` runs the plant at its connection as built and at 200 MW, which nothing reaches.
With no spill to store, the battery's value at 200 MW is arbitrage: the plant's own energy
sold at better prices. The difference is the connection limit's effect: the spill the battery
stores, net of the discharge the limit holds back.

The battery's value by connection ([`decompose_2024.csv`](reports/decompose_2024.csv), [`decompose_2024_conn-30.csv`](reports/decompose_2024_conn-30.csv), [`decompose_2025.csv`](reports/decompose_2025.csv), [`decompose_2025_conn-30.csv`](reports/decompose_2025_conn-30.csv)):

| Year | Connection as built MW | The battery's value as built EUR | The battery's value at 200 MW EUR | Connection limit's effect EUR | Share of the value as built |
|---|---:|---:|---:|---:|---:|
| 2024 | 60 | 1,240,765 | 1,240,765 | 0 | 0.0 % |
| 2024 | 30 | 1,208,390 | 1,240,765 | -32,376 | -2.7 % |
| 2025 | 60 | 1,462,920 | 1,462,920 | 0 | 0.0 % |
| 2025 | 30 | 1,425,166 | 1,462,920 | -37,754 | -2.6 % |

At 60 MW the effect is 0: in 2025 the plant's peak generation plus the battery's full 20 MW
stays below 60 MW, so it is 0 by construction, and in 2024 B2 loses nothing measurable to
the limit. 30 MW is the widest connection of the sweep that the plant's generation exceeds in
both years, and there the effect is negative. On national profiles the battery earns from
arbitrage, not from storing spill. That arbitrage includes storing energy that would
otherwise be curtailed at negative prices: at 60 MW, B2 curtails 6,715 MWh in 2024 against
9,896 MWh without the battery, and 8,154 against 11,899 MWh in 2025. Forecast-error
management, the third source in H1, needs a schedule settled at reBAP, which no rung commits.

### 0.3 The negative-price rule by vintage (RQ4)

**The premium.** The law pays each technology max(0, applicable value - market value) on its
own export, wherever the premium is payable. Plants commissioned or awarded before 2023 are
paid against the technology's monthly market value; plants commissioned and, if tendered,
awarded from 2023 on, against its annual value (EEG 2023 Anlage 1 Nr. 2). The model pays the
plant one blended rate per period, the two premiums weighted by its own available generation
in the window (`market.premium_table`). The market values are computed proxies: the
day-ahead price weighted by national feed-in (Anlage 1 Nr. 3.3, 4.3). The weights are
capacity factors, feed-in over each month's fleet, so an annual value weighs the months
slightly differently from their feed-in (`data.market_value_weights`). The premium is
legally settled on the values the TSOs publish, which this project does not load.
`market.market_values` expects the proxy to run high, so the premiums run low; no committed
data measures by how much.

There are two vintages. The **recent** one is the default plant of every other table: its
applicable values are 73.5 EUR/MWh for wind and 68.0 for PV, the Bundesnetzagentur's
ceilings for the 2025 tenders, not an award, and it is paid against the annual market value.
Wind's ceiling was the same in 2024; PV's was 73.7 EUR/MWh (section 13). Limitation 9 says
which way the ceilings bias the premiums. The **older** one, at 95.0 and 90.0 EUR/MWh against
the monthly value, is a sensitivity.

Premium by vintage, the mean over the year's quarter-hours ([`negprice_2024.csv`](reports/negprice_2024.csv), [`negprice_2025.csv`](reports/negprice_2025.csv); by month in [`negprice_2024_premium.csv`](reports/negprice_2024_premium.csv), [`negprice_2025_premium.csv`](reports/negprice_2025_premium.csv)):

| Year | Vintage | Market value | Wind market value EUR/MWh | PV market value EUR/MWh | Wind premium EUR/MWh | PV premium EUR/MWh | Plant rate EUR/MWh | No premium for |
|---|---|---|---:|---:|---:|---:|---:|---|
| 2024 | AW 73.5 (recent onshore) | annual | 64.44 | 46.29 | 9.06 | 21.71 | 11.77 | none |
| 2024 | AW 95.0 (older vintage) | monthly | by month | by month | 31.09 | 34.09 | 33.55 | PV in 2024-11, PV in 2024-12 |
| 2025 | AW 73.5 (recent onshore) | annual | 77.37 | 45.87 | 0.00 | 22.13 | 5.23 | wind in 2025 |
| 2025 | AW 95.0 (older vintage) | monthly | by month | by month | 18.93 | 32.03 | 24.55 | PV in 2025-01, wind in 2025-02, PV in 2025-02, PV in 2025-11, PV in 2025-12 |

**The rules, as implemented** (`market.vintage_rules`; `market.py` cites the statute texts).
A plant's vintage is its commissioning date or, for a tendered plant, the bid date of its
tender where EEG § 100 says so. `none` always pays the premium. The rules from `six_hour` to
`three_hour` remove it for the whole run of negative prices once the run lasts that many
hours. Runs are counted in calendar hours, and an hour counts as negative when the mean of its
quarter-hour prices is negative (§ 100 (45) EEG 2023). `new_2025` removes the premium in every
negative period. The threshold of the vintage from 2023 to 24 February 2025 falls by calendar
year: four hours in 2023, three in 2024 and 2025, two in 2026 and one from 2027. Not
modelled: the § 51a extension of the support period and the small-plant exemptions of
§ 51 (2).

Negative-price rule, calendar year 2024 ([`negprice_2024.csv`](reports/negprice_2024.csv)):

| Rule | Vintage that carries it | Recent: B0 EUR | Recent: B2 EUR | Recent: B2 chosen curtailment MWh | Older: B0 EUR | Older: B2 EUR | Older: B2 chosen curtailment MWh |
|---|---|---:|---:|---:|---:|---:|---:|
| `none` | before 2016 | 7,877,970 | 9,176,021 | 1,982 | 10,317,999 | 11,543,480 | 377 |
| `six_hour` | 2016-2020 | 7,808,313 | 9,156,947 | 4,762 | 10,090,554 | 11,429,188 | 4,632 |
| `four_hour` | 2021-2022 | 7,777,402 | 9,144,567 | 6,387 | 9,992,596 | 11,372,698 | 6,387 |
| `three_hour` | 2023 to 24 Feb 2025 | 7,768,835 | 9,142,232 | 6,660 | 9,963,954 | 11,362,717 | 6,660 |
| `new_2025` | from 25 Feb 2025 (counterfactual in 2024) | 7,761,531 | 9,141,626 | 6,715 | 9,940,533 | 11,360,720 | 6,715 |

Negative-price rule, calendar year 2025 ([`negprice_2025.csv`](reports/negprice_2025.csv)):

| Rule | Vintage that carries it | Recent: B0 EUR | Recent: B2 EUR | Recent: B2 chosen curtailment MWh | Older: B0 EUR | Older: B2 EUR | Older: B2 chosen curtailment MWh |
|---|---|---:|---:|---:|---:|---:|---:|
| `none` | before 2016 | 7,583,580 | 9,142,966 | 3,208 | 9,654,490 | 11,139,976 | 223 |
| `six_hour` | 2016-2020 | 7,539,491 | 9,137,003 | 6,828 | 9,335,617 | 10,956,453 | 6,505 |
| `four_hour` | 2021-2022 | 7,527,177 | 9,135,236 | 7,855 | 9,242,119 | 10,911,111 | 7,791 |
| `three_hour` | 2023 to 24 Feb 2025 | 7,523,238 | 9,134,682 | 8,112 | 9,216,033 | 10,902,689 | 8,052 |
| `new_2025` | from 25 Feb 2025 | 7,521,348 | 9,134,605 | 8,154 | 9,205,149 | 10,901,832 | 8,073 |

B1 equals B0 in every row, because the 60 MW connection never binds, so the tables leave it
out. Each row runs one rule on both vintages, as a sensitivity. Under the statute the older
vintage (monthly value, so dated before 2023) carries `none`, `six_hour` or `four_hour`, and
the recent vintage carries `three_hour` or `new_2025`. No plant carried `new_2025` before
25 February 2025, so on the prices before that day its row is a counterfactual.

B0 cannot react, so its loss from `none` to a rule is the premium the rule removes, at the
model's blended rate. B2 curtails more with every tightening and loses less than B0 to every
rule. Part of that is curtailing, which needs no battery; `negprice` runs no "B2 no battery",
so the tables do not split the two.

**The blended rate understates what each rule removes.** B0 exports all of its generation,
as the connection never binds, so its premium can also be paid per technology, as the law
pays it (`market.premium_by_technology`, the column `full_export_premium_by_technology_eur`).
Under `none` the two agree. Under every rule the loss per technology is larger, from 4 % more
(older vintage, 2024) to 107 % more (recent vintage, 2025): the steps a rule suspends hold
more PV than the period as a whole, and PV's mean premium is above wind's in every row of
the premium table.

B0's loss of premium from `none`, at the blended rate and paid per technology ([`negprice_2024.csv`](reports/negprice_2024.csv), [`negprice_2025.csv`](reports/negprice_2025.csv)):

| Year | Vintage | Paid | `six_hour` EUR | `four_hour` EUR | `three_hour` EUR | `new_2025` EUR |
|---|---|---|---:|---:|---:|---:|
| 2024 | AW 73.5 (recent onshore) | at the blended rate | 69,657 | 100,567 | 109,135 | 116,439 |
| 2024 | AW 73.5 (recent onshore) | per technology | 86,089 | 122,229 | 133,470 | 144,001 |
| 2024 | AW 95.0 (older vintage) | at the blended rate | 227,445 | 325,403 | 354,045 | 377,466 |
| 2024 | AW 95.0 (older vintage) | per technology | 236,528 | 339,435 | 369,656 | 395,511 |
| 2025 | AW 73.5 (recent onshore) | at the blended rate | 44,089 | 56,403 | 60,342 | 62,232 |
| 2025 | AW 73.5 (recent onshore) | per technology | 78,553 | 113,899 | 124,192 | 128,693 |
| 2025 | AW 95.0 (older vintage) | at the blended rate | 318,874 | 412,371 | 438,458 | 449,341 |
| 2025 | AW 95.0 (older vintage) | per technology | 357,521 | 476,579 | 508,823 | 522,479 |

B2's export cannot be paid per technology in this model: the battery mixes wind and PV
energy, and the settlement does not track whose energy it holds, as § 19 (3) EEG 2023 would
need. So how the
blend moves B2's loss, and with it what storage and curtailing recover from a rule, is not
measured. A second approximation does favour storage: the rule applies at the step of
export, so energy charged during a suspension earns the premium when it is sold later
(Limitation 4). B0's loss minus B2's loss is what storage and curtailing recover in the
model; the export-step rule overstates it, and the blend's effect on it is not known.

### 0.4 B3 on Energy-Charts data with synthetic forecasts: two 30-day windows of 2025

B3 re-solves the LP every quarter-hour over the next 24 hours and applies the first step. Its
forecasts are synthetic: the truth with a 15 % AR(1) error, drawn with seed 0 for the table
below and with seeds 1 and 2 for the one after it (Limitation 5).
It knows the current quarter-hour exactly, and its negative-price mask comes from the true
prices, so its recovery is optimistic; the last table of this section replaces the price
forecast and the mask with a day-ahead price forecast, while a wind and PV forecast layer
(WP6) is not built. It plans each
month on the previous month's realised premium rate, computed against that month's market
value: December 2024's in the January window and June 2025's in the July window. Every rung
is settled on the realised annual market value of 2025, at the plant's rate for the window's
own wind/PV mix.

B3 on 30 days of Energy-Charts data, with synthetic forecasts ([`ladder_2025-01-01_30d.csv`](reports/ladder_2025-01-01_30d.csv), [`ladder_2025-07-01_30d.csv`](reports/ladder_2025-07-01_30d.csv)):

| Window, Berlin time | B0 EUR | B1 EUR | B2 EUR | B3 EUR | B3's share of the B1-to-B2 gain | Premium settled on EUR/MWh | Premium B3 planned on EUR/MWh |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 to 30 January 2025 | 909,588 | 909,588 | 1,001,511 | 996,131 | 94.1 % | 1.48 | 0.00 |
| 1 to 30 July 2025 | 554,137 | 554,137 | 656,922 | 652,164 | 95.4 % | 8.74 | 27.34 |

The connection never binds in either window, so B1, which only stores spill, earns exactly
what B0 earns, and the gain from B1 to B2 is really the gain from B0 to B2. B3 recovers most
of it, although in July it plans on a premium far above the one it is settled on. B3's solve
times are in the CSVs (`b3_solve_time_*`); fifteen runs shared one laptop, so they give an
order of magnitude only.

B3 over three seeds of its forecast errors, as its share of the B1-to-B2 gain ([`ladder_2025-01-01_30d.csv`](reports/ladder_2025-01-01_30d.csv), [`ladder_2025-01-01_30d_seed-1.csv`](reports/ladder_2025-01-01_30d_seed-1.csv), [`ladder_2025-01-01_30d_seed-2.csv`](reports/ladder_2025-01-01_30d_seed-2.csv), [`ladder_2025-07-01_30d.csv`](reports/ladder_2025-07-01_30d.csv), [`ladder_2025-07-01_30d_seed-1.csv`](reports/ladder_2025-07-01_30d_seed-1.csv), [`ladder_2025-07-01_30d_seed-2.csv`](reports/ladder_2025-07-01_30d_seed-2.csv)):

| Window, Berlin time | Seed 0 | Seed 1 | Seed 2 | Mean | Lowest | Highest |
|---|---:|---:|---:|---:|---:|---:|
| 1 to 30 January 2025 | 94.1 % | 94.2 % | 94.8 % | 94.4 % | 94.1 % | 94.8 % |
| 1 to 30 July 2025 | 95.4 % | 96.2 % | 94.3 % | 95.3 % | 94.3 % | 96.2 % |

B0, B1 and B2 earn the same in all three tables of a window, as the seed draws only B3's
forecast errors. Three draws show how far one draw moves B3's share; they are too few to
give it a distribution.

#### B3 on a day-ahead price forecast

Here B3 plans on a forecast of the day-ahead price instead of the synthetic one. The forecast
for a delivery day D is issued at 12:00 Berlin time on D-1, when the day-ahead auction
closes, from what is published by then ([`src/hybrid/price_forecast.py`](src/hybrid/price_forecast.py)).
Energy-Charts serves the TSO forecasts without a publication time, so the times below are the
deadlines of the EU transparency regulation 543/2013, not observed ones:

| Input | Published | Known at 12:00 on D-1 |
|---|---|---|
| Day-ahead prices up to the end of D-1 | after the auction at 12:00 on D-2 | yes |
| TSO day-ahead load forecast for D | by 10:00 on D-1 (Art. 6.1(b)) | yes |
| TSO day-ahead wind and solar forecast for D-1 | by 18:00 on D-2 (Art. 14.1(d)) | yes |
| TSO day-ahead wind and solar forecast for D | by 18:00 on D-1 (Art. 14.1(d)) | no |
| Calendar: hour, weekday, national holiday, season | always | yes |

The forecast ladder follows Project 03's: the price of the same hour a week earlier, then a
linear regression and LightGBM on every input known at the gate. Two references follow that a
controller at the gate could not have had: LightGBM that also reads the TSO's wind and solar
forecast for D, which shows what a wind and PV forecast at the gate would add, and the
realised price. Each model is fitted once per window, on every delivery hour from 2 January
2024 to the last hour before the window, with fixed settings that were not tuned on either
window.

B3 prices every quarter-hour after the current one on the forecast, also those whose price
has cleared already, and takes its negative-price mask from the forecast. A quarter-hour whose
forecast is not issued yet when B3 decides, before 12:00 on the day before it, is priced at
the forecast for 24 hours earlier, so B3 never reads a forecast before it exists. Its wind and
PV forecasts are the synthetic ones of the seed-0 ladder table, so the price forecast is all
that changes; B0, B1 and B2 earn there what they earn in that table.

B3's recovery by price forecast, against the synthetic forecast ([`ladder_2025-01-01_30d.csv`](reports/ladder_2025-01-01_30d.csv), [`price_forecast_2025-01-01_30d.csv`](reports/price_forecast_2025-01-01_30d.csv), [`ladder_2025-07-01_30d.csv`](reports/ladder_2025-07-01_30d.csv), [`price_forecast_2025-07-01_30d.csv`](reports/price_forecast_2025-07-01_30d.csv)):

| Window, Berlin time | Price forecast | Known at 12:00 on D-1 | Mean absolute error EUR/MWh | Negative-price hours forecast negative | B3 EUR | B3's share of the B1-to-B2 gain |
|---|---|---|---:|---:|---:|---:|
| 1 to 30 January 2025 | synthetic: the truth with a 15 % AR(1) error | no | n/a | n/a | 996,131 | 94.1 % |
| 1 to 30 January 2025 | last week | yes | 54.19 | 0 of 14 | 927,529 | 19.5 % |
| 1 to 30 January 2025 | linear regression | yes | 35.26 | 0 of 14 | 941,151 | 34.3 % |
| 1 to 30 January 2025 | LightGBM | yes | 35.81 | 0 of 14 | 940,071 | 33.2 % |
| 1 to 30 January 2025 | LightGBM with TSO wind and PV | no | 20.35 | 4 of 14 | 964,529 | 59.8 % |
| 1 to 30 January 2025 | realised price | no | 0.00 | 14 of 14 | 1,001,144 | 99.6 % |
| 1 to 30 July 2025 | synthetic: the truth with a 15 % AR(1) error | no | n/a | n/a | 652,164 | 95.4 % |
| 1 to 30 July 2025 | last week | yes | 18.90 | 6 of 12 | 623,124 | 67.1 % |
| 1 to 30 July 2025 | linear regression | yes | 15.74 | 6 of 12 | 627,091 | 71.0 % |
| 1 to 30 July 2025 | LightGBM | yes | 20.70 | 7 of 12 | 619,951 | 64.0 % |
| 1 to 30 July 2025 | LightGBM with TSO wind and PV | no | 15.05 | 9 of 12 | 633,002 | 76.7 % |
| 1 to 30 July 2025 | realised price | no | 0.00 | 12 of 12 | 656,598 | 99.7 % |

The mean absolute error is taken over the window's delivery hours. On every forecast known at
the gate, B3 keeps far less of the gain than on the synthetic forecast, and least in January,
the window with the higher mean price, where none of them forecast any of the negative hours.
The TSO's wind and PV forecast for D recovers more than any of them in both windows; a wind
and PV forecast at the gate, from weather forecasts, would have to take its place, as the
TSO's is published too late. The realised price keeps the synthetic generation errors and
recovers almost all of the gain, so the price forecast is where B3 loses it. In both windows
the four forecasts rank the same by mean absolute error as by B3's revenue. Two windows of
30 days are too few to rank the three forecasts known at the gate beyond them.

### 0.5 B3 against a terminal value, on synthetic inputs

Every input of this table is synthetic, from `hybrid.synthetic`: the portfolio showcase's
three days of wind, PV and price shapes, the default plant behind a 40 MW connection, B3 on a
12-hour horizon, and one fixed premium of 8 EUR/MWh for every rung. It crosses B3's forecast
error with a linear terminal value on the energy stored at the end of each plan.

B3 ablation on synthetic inputs ([`b3_ablation_synthetic_demo.csv`](reports/b3_ablation_synthetic_demo.csv)):

| Forecast error | Terminal value | B0 EUR | B1 EUR | B2 EUR | B3 EUR | B3's share of the B1-to-B2 gain | Energy B3 holds at the end MWh |
|---|---|---:|---:|---:|---:|---:|---:|
| 0 % | off | 190,105 | 197,153 | 198,625 | 198,625 | 100.0 % | 2.0 |
| 0 % | on | 190,105 | 197,153 | 198,625 | 195,058 | -142.4 % | 34.3 |
| 15 % | off | 190,105 | 197,153 | 198,625 | 198,435 | 87.1 % | 2.0 |
| 15 % | on | 190,105 | 197,153 | 198,625 | 194,517 | -179.1 % | 38.0 |

Under perfect forecasts and without a terminal value, B3 matches B2. With the linear terminal
value B3 falls below B1, and it ends the window holding energy it never sells. That is why
the terminal value is off by default (`baselines.default_terminal_price`).

### 0.6 aFRR capacity reserved by the battery (RQ5)

**What is modelled** (`reserve.py`, `afrr_rungs.py`). The battery sells capacity in the 12
daily 4-hour products of the aFRR capacity market, positive and negative, **without
activation**: no balancing energy is called, paid or taken from the store. The auction pays as
bid. A bid is the same product's German average of the day before, and it is accepted at or
below the realised German marginal; counting a bid equal to the marginal as accepted is an
assumption, as equal bids are settled by lot (MfRRA § 20 (8)). The battery is taken not to
move the marginal. B2, with perfect foresight, reserves continuous MW without the floor below,
and its rounding bound says at most how much capacity revenue those two relaxations
overstate. B3 bids whole MW at 09:00 for the next day, learns at 09:30 which bids were
accepted, and is paid those. It has no bid for a window's first day, so on the bid prices
nothing is paid for that day. While a product is reserved, the battery keeps four hours of the
positive MW in store and room for one hour of the negative MW, and for B3 at least 15 minutes
of its 20 MW in each reserved direction. Positive reserve keeps headroom on the connection,
and the plant keeps exporting at least the negative reservation, so that a call would never
draw from the grid. B3 plans what its reservations rest on with generation derated by 30 %,
two of its forecast errors. A product that falls short is charged on its largest
shortfall, for all its hours: that capacity payment is taken back, and each such MWh costs
10,000 EUR on top.

B0 and B1 reserve nothing, so aFRR changes neither. A rung's **aFRR value** is its net revenue
with aFRR less without, on the same window and the same forecasts. The connections are 20, 30
and 60 MW. The mean MW are time-weighted: the mean over the window's quarter-hours, so a
product counts by its length, and the first day counts with what was held on it, which is
nothing on the bid prices.

**The accepted share** below is the bid rule's, not a rung's: over the window's products after
its first day, the share whose bid price is at or below the realised marginal. It does not
depend on how many MW anyone offered.

aFRR capacity prices by window, the realised German average over its products ([`afrr_2024_fast.csv`](reports/afrr_2024_fast.csv), [`afrr_2024-01-01_30d.csv`](reports/afrr_2024-01-01_30d.csv), [`afrr_2024-07-01_30d.csv`](reports/afrr_2024-07-01_30d.csv), [`afrr_2025_fast.csv`](reports/afrr_2025_fast.csv), [`afrr_2025-01-01_30d.csv`](reports/afrr_2025-01-01_30d.csv), [`afrr_2025-07-01_30d.csv`](reports/afrr_2025-07-01_30d.csv)):

| Window, Berlin time | Positive: mean EUR/MW/h | Negative: mean EUR/MW/h | Positive: median EUR/MW/h | Negative: median EUR/MW/h | Positive: bid rule accepted | Negative: bid rule accepted |
|---|---:|---:|---:|---:|---:|---:|
| calendar year 2024 | 13.14 | 10.84 | 9.86 | 5.34 | 69.1 % | 66.3 % |
| 1 to 30 January 2024 | 6.26 | 6.41 | 4.71 | 4.81 | 74.7 % | 55.2 % |
| 1 to 30 July 2024 | 15.89 | 15.36 | 14.00 | 10.63 | 67.8 % | 74.1 % |
| calendar year 2025 | 17.96 | 15.65 | 12.32 | 4.42 | 59.8 % | 71.6 % |
| 1 to 30 January 2025 | 12.60 | 4.89 | 7.69 | 2.95 | 66.7 % | 68.4 % |
| 1 to 30 July 2025 | 14.59 | 16.03 | 11.51 | 5.00 | 58.0 % | 74.7 % |

aFRR capacity in B2, calendar years, four hours up, on the bid prices ([`afrr_2024_fast.csv`](reports/afrr_2024_fast.csv), [`afrr_2025_fast.csv`](reports/afrr_2025_fast.csv)):

| Year | Connection MW | B2 without aFRR EUR | B2's aFRR value EUR | Capacity paid EUR | Mean positive MW | Mean negative MW | Rounding bound EUR |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2024 | 20 | 8,563,383 | 624,699 | 868,912 | 1.61 | 6.61 | 54,575 |
| 2024 | 30 | 9,060,170 | 591,888 | 843,738 | 1.89 | 5.80 | 43,889 |
| 2024 | 60 | 9,141,626 | 580,417 | 834,259 | 1.97 | 5.56 | 43,149 |
| 2025 | 20 | 8,770,817 | 1,041,938 | 1,392,051 | 1.38 | 6.52 | 83,166 |
| 2025 | 30 | 9,089,571 | 1,018,439 | 1,387,346 | 1.60 | 5.71 | 64,931 |
| 2025 | 60 | 9,134,605 | 1,002,733 | 1,380,123 | 1.62 | 5.50 | 63,785 |

B2's aFRR value by energy band and price basis, calendar years ([`afrr_2024_fast.csv`](reports/afrr_2024_fast.csv), [`afrr_2025_fast.csv`](reports/afrr_2025_fast.csv), [`afrr_2024_fast_up-hours-1.csv`](reports/afrr_2024_fast_up-hours-1.csv), [`afrr_2025_fast_up-hours-1.csv`](reports/afrr_2025_fast_up-hours-1.csv), [`afrr_2025_fast_basis-average.csv`](reports/afrr_2025_fast_basis-average.csv), [`afrr_2025_fast_basis-marginal.csv`](reports/afrr_2025_fast_basis-marginal.csv)):

| Year | Connection MW | 4 hours up, bid EUR | 1 hour up, bid EUR | 4 hours up, average EUR | 4 hours up, marginal EUR |
|---|---:|---:|---:|---:|---:|
| 2024 | 20 | 624,699 | 857,478 | not run | not run |
| 2024 | 30 | 591,888 | 1,081,122 | not run | not run |
| 2024 | 60 | 580,417 | 1,172,653 | not run | not run |
| 2025 | 20 | 1,041,938 | 1,293,245 | 1,764,761 | 3,411,157 |
| 2025 | 30 | 1,018,439 | 1,591,034 | 1,760,337 | 3,436,587 |
| 2025 | 60 | 1,002,733 | 1,699,922 | 1,743,371 | 3,416,451 |

**The energy band decides how the value moves with the connection.** With four hours of energy
behind positive reserve, B2's aFRR value falls with each wider connection in both years. With
one hour it is larger and rises with each wider connection. Four hours is the default, because
without grid charging the model has no storage management that would secure four hours of
positive delivery with less energy in store; one hour is a sensitivity that needs such a
concept. What is paid matters as much: in 2025 at 60 MW, B2's aFRR value is
1,002,733 EUR on the bid prices, 1,743,371 EUR if paid the realised
average and 3,416,451 EUR if paid the marginal. The last two need prices
nobody knows when bidding, so only B2 runs on them.

B3's aFRR value on four 30-day windows ([`afrr_2024-01-01_30d.csv`](reports/afrr_2024-01-01_30d.csv), [`afrr_2024-07-01_30d.csv`](reports/afrr_2024-07-01_30d.csv), [`afrr_2025-01-01_30d.csv`](reports/afrr_2025-01-01_30d.csv), [`afrr_2025-07-01_30d.csv`](reports/afrr_2025-07-01_30d.csv)):

| Window, Berlin time | Connection MW | B2's aFRR value EUR | B3's aFRR value EUR | B3's share of B2's | B3 mean positive MW | B3 mean negative MW | B3 reserve not held MWh |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1 to 30 January 2024 | 20 | 36,621 | 20,983 | 57.3 % | 1.19 | 6.63 | 0.55 |
| 1 to 30 January 2024 | 30 | 33,520 | 22,495 | 67.1 % | 1.81 | 5.83 | 0.00 |
| 1 to 30 January 2024 | 60 | 30,766 | 23,246 | 75.6 % | 2.14 | 5.41 | 0.00 |
| 1 to 30 July 2024 | 20 | 62,925 | 40,535 | 64.4 % | 1.57 | 3.09 | 0.00 |
| 1 to 30 July 2024 | 30 | 62,841 | 40,969 | 65.2 % | 1.71 | 2.72 | 0.00 |
| 1 to 30 July 2024 | 60 | 62,786 | 41,079 | 65.4 % | 1.71 | 2.69 | 0.00 |
| 1 to 30 January 2025 | 20 | 26,324 | 13,922 | 52.9 % | 1.32 | 5.08 | 0.00 |
| 1 to 30 January 2025 | 30 | 23,643 | 12,563 | 53.1 % | 1.75 | 3.53 | 0.00 |
| 1 to 30 January 2025 | 60 | 21,309 | 11,549 | 54.2 % | 1.78 | 2.42 | 0.00 |
| 1 to 30 July 2025 | 20 | 89,052 | 52,887 | 59.4 % | 1.99 | 3.03 | 0.00 |
| 1 to 30 July 2025 | 30 | 89,314 | 54,934 | 61.5 % | 2.23 | 2.89 | 0.00 |
| 1 to 30 July 2025 | 60 | 89,241 | 55,146 | 61.8 % | 2.24 | 2.83 | 0.00 |

B3 recovers a part of B2's aFRR value, on one draw of its forecast errors (seed 0); no other
seed was run with aFRR. In these tables `afrr_committed_days` counts gates, one per day after
the window's first, each counted whether or not its plan was solved and whether it bid any MW;
a failed gate would be included. It is 29 in every window, and no gate and no re-plan failed.
One row holds less than it sold: at 20 MW, 1 to 30 January 2024, B3 misses 0.55
MWh of negative reserve, which costs 5,478 EUR in penalty and
10 EUR of capacity payment, both inside its aFRR value.

These values are for capacity alone. What activation would earn, and what it would do to the
stored energy, is not modelled.

### 0.7 Defects the ladder invariant caught

No rung may beat B2, perfect foresight, on revenue before imbalance, beyond the solver's
rounding (`ladder_tolerance_eur` in every table). `baselines.run_ladder` raises otherwise.

**The market value was once derived from the plant's own export.** A controller that
correctly curtails during negative prices concentrates its output in high-price hours. That
raised its own apparent market value and cut its own premium, so perfect foresight scored
below a do-nothing baseline. The market value is a national figure that one plant cannot
move; it is now exogenous. The invariant then covered B3 only; it now covers every rung,
which would have caught this at once.

**Two B3 defects** surfaced when the portfolio showcase first printed live numbers, on
19 September 2026:

1. **Plan execution.** B3 applied the curtailment fraction it planned on forecast generation
   to the true generation, and so discarded energy the connection could have taken. It now
   executes planned curtailment only where the effective price is negative; elsewhere the
   safety layer stores what the connection cannot take, as far as the battery has room, and
   curtails the rest (`plant.dispatch_step`).
2. **Terminal value.** A linear value on end-of-horizon storage, set at the upper quartile of
   the plan's effective price (`baselines.default_terminal_price`), made B3 hoard energy and
   lose to B1 (0.5). Project 01 met a similar failure with a value set at the retail import
   price, and now values stored energy at a monthly price fitted on a past year from the
   perfect-foresight LP's shadow prices. B3 here runs without a terminal value; a fitted one
   has not been tried.

`test_rolling_mpc_beats_the_rule_based_baseline` asserts that B3 beats B1 on a synthetic
window. Curtailment is also classified by cause: what the connection would force anyway is
*forced*, and only the rest is *chosen*. Before, every curtailment a plan asked for counted
as chosen, including what the connection forced.

> **Principal caveat on this dataset.** Wind and PV are national capacity factors, far
> smoother than any single site. Their largest combined factor stays well below 1 (Windows),
> so a connection at 75 % of the installed 80 MW never binds and the curtailment problem this
> project is about hardly arises. That is why the sweep runs down to 20 MW, a quarter of the
> installed capacity. On site-level data the curve would sit further right and curtailment
> would be larger. Site-level generation data is the top acquisition priority.

---

## 1. Background and motivation

Co-location is a growing build pattern in Germany: wind and PV behind a shared grid
connection point, increasingly with a battery. Since January 2025 the connection may be
deliberately **undersized** against the sum of the nameplate ratings (grid overbuilding under
the Solarspitzengesetz), a case for which the wind and PV synergy matters
([BDEW, 2025](https://www.bdew.de/online-magazin-zweitausend50/groesse/hybridparks-energiewende/)).
That undersizing is the source of both the value and the difficulty.

The control problem has four interacting features. This project models the first two; the
other two are motivation for future work.

**A shared, binding connection constraint.** When wind and PV peak together, something must
give: curtail, or charge the battery. The choice depends on price, state of charge, forecast
and remuneration regime. *Modelled; on national profiles the connection binds only below
the plant's peak generation, 42.5 MW in 2024 and 38.3 MW in 2025: in the sweep, at 40 MW and
below in 2024 and at 30 MW and below in 2025 (section 0).*

**A discontinuous revenue function.** Under EEG direct marketing the plant earns the market
price plus the market premium, except during negative prices, when `§ 51 EEG` removes the
premium. How long prices must stay negative before it goes depends on the plant's vintage;
the 2025 Solarspitzengesetz removes it in every negative period for new plants. The best
action in a negative-price quarter-hour can differ completely from the one a quarter-hour
earlier. *Modelled, for every vintage (0.3).*

**Forecast error.** A real plant commits a quarter-hourly schedule day-ahead and pays or earns
reBAP on the deviation. With 80 MW of weather-driven capacity, forecast error, not arbitrage
skill, would then set the variance of the result, and a distributional policy might beat a
point-forecast MPC. *Not modelled: no rung commits a schedule, so imbalance is 0 in every
table.*

**Overrides.** Under Redispatch 2.0 the network operator can order the plant down, and
ordered curtailment settles differently from chosen curtailment. *Not modelled: no command
applies an order.*

**Relationship to the author's other work.** This project is the public-data, utility-scale
counterpart to the applied industrial thesis work. It uses no company data, so every result is
publishable and reproducible from open sources.

---

## 2. Regulatory and market context

| Instrument | How it enters the model |
|-----------|-------------------------|
| **EEG direct marketing** (`§§ 20 ff. EEG`) | Revenue = day-ahead price + market premium - marketing fee (3 EUR/MWh). Per technology, premium = max(0, applicable value - market value): the monthly market value for plants commissioned or awarded before 2023, the annual value from 2023 on (Anlage 1 Nr. 2 EEG 2023). The plant is paid one blended rate, the two premiums weighted by its generation in the period, which understates what a negative-price rule removes (0.3). The market value is a national figure, so the objective stays separable in time. It is computed as a proxy (0.3) |
| **Negative-price rule** (`§ 51 EEG`, tightened by the 2025 Solarspitzengesetz) | Implemented per vintage: none before 2016; six hours (2016-2020) or four hours (2021-2022) of negative prices remove the premium for the whole run; the threshold of the vintage from 2023 to 24 February 2025 falls from four hours in 2023 to one from 2027; from 25 February 2025, every negative period. **Not modelled:** the § 51a extension of the support period and the § 51 (2) small-plant exemptions |
| **Remote controllability** (`§ 9 EEG`) | The technical basis of an override channel. **Not modelled** |
| **Redispatch 2.0** (`§§ 13a, 14c EnWG`) | **Not modelled:** no command applies an order; its settings in `MarketConfig` are inert |
| **Grid connection capacity** | The plant's export limit (`PlantConfig.conn_mw`, 60 MW), enforced in every quarter-hour; `sizing` sweeps it from 20 to 60 MW |
| **Imbalance settlement / reBAP** | `market.settle` prices a deviation from a committed schedule at reBAP, but no rung commits a schedule, so imbalance is 0 in every table. The reBAP series is synthetic |
| **Balancing markets** | aFRR capacity reserved by the battery in the 4-hour products, off by default and switched on by the `afrr` command (0.6). **Not modelled:** activation and the balancing energy market, FCR and mFRR |
| **Storage regulatory treatment** | `PlantConfig.grid_charging_allowed` is off in every table. With it on, the LP still cannot buy from the grid, because its export stays at or above 0, and `run_ladder` refuses a run in which a rung charged grid energy while a premium is paid. **Not modelled** |

---

## 3. Scope and objectives

### In scope, as built

- A 15-minute co-located plant: national capacity factors scaled to 50 MW of wind and 30 MWp
  of PV, a battery with efficiency, state-of-charge limits and linear throughput wear, and a
  shared connection point.
- The benchmark ladder B0 to B3, and B2 without a battery.
- Settlement on the day-ahead price and the EEG market premium, computed per technology and
  paid as one blended plant rate, with the negative-price rule of each vintage.
- Curtailment split by cause: chosen, an economic decision, and forced by the connection.
- A connection-capacity sweep at a fixed battery.
- aFRR capacity reserved by the battery, without activation, in B2 and B3 (0.6).

### Not built

- A learned policy (future work; see the note at the top).
- Wind power curves, a wake model, and a PV and inverter model such as `pvlib`: generation is
  a national capacity factor times the rating.
- A day-ahead schedule, intraday trading and imbalance exposure.
- Redispatch orders, and aFRR activation.
- A battery size sweep.

### Out of scope

- Wake steering and turbine-level control (item B3 of the
  [idea backlog](../../docs/06-idea-backlog.md), not the ladder rung).
- Grid connection studies and detailed power quality.
- PPA structuring and hedging strategy (a natural extension, noted).
- Long-term investment appraisal.

### Objectives

1. Quantify the value of co-location plus storage against separate operation of the same
   assets, under German rules. *Partly: B2 against B0 (0.1) measures what the battery and
   curtailing at low prices add behind the shared connection, with perfect foresight, and
   0.1 splits the two. Separate operation, with connections of their own and a battery that
   may charge from the grid, is not modelled.*
2. Determine the optimal degree of connection undersizing, and how it shifts with battery size
   and with the negative-price regime. *Revenue by connection size for one battery under the
   rule of the newest plants (0.1); no cost is modelled, so there is no optimum.*
3. Establish how much of the battery's value comes from forecast-error management, arbitrage
   and curtailment avoidance. *Arbitrage against the connection limit's effect (0.2);
   forecast-error management needs a schedule.*
4. Test whether a distributional learned policy beats a tuned MPC where the imbalance tail
   dominates. *Future work.*
5. Quantify the economic effect of the negative-price rule's tightening, by plant vintage.
   *Done for B0, at the blended rate and per technology; for B2 at the blended rate only
   (0.3).*

---

## 4. Research questions and hypotheses

| # | Research question | Hypothesis | Status |
|---|-------------------|-----------|--------|
| RQ1 | Where does the battery's value in a hybrid plant actually come from? | H1: Forecast-error management and curtailment avoidance dominate pure arbitrage at realistic German connection ratios; the ordering reverses only at high connection headroom | Not supported on national profiles: the connection limit's effect is 0 at 60 MW and negative at 30 MW, so the battery's value is arbitrage, storing energy that would be curtailed at negative prices included; the tables do not split that part out (0.2). Forecast-error management cannot be measured without a schedule |
| RQ2 | What is the optimal connection-capacity ratio? | H2: Well below the sum of nameplates, with the optimum shifting **upward** as the negative-price rule tightens (curtailment becomes cheap, so firm export capacity is worth less) | Not tested: B2's revenue and the battery's own value rise with the connection at every step (0.1), but no cost is modelled, and the sweep runs under one rule only |
| RQ3 | Does a learned policy beat rolling MPC? | H3: Yes, modestly, and specifically in high-forecast-error periods, by managing imbalance-tail risk that a point-forecast MPC ignores | Future work, once every rung commits a day-ahead schedule settled at reBAP (note at the top) |
| RQ4 | What does the tightened negative-price rule cost a new plant relative to an old one? | H4: Material, and partly recoverable by storage; quantifying "partly" is the deliverable | Measured by vintage (0.3), at the blended premium rate, which understates what each rule removes from B0 by 4 % to 107 %. B2 loses less than B0, but how much storage and curtailing recover is not established, and curtailing is not split from the battery |
| RQ5 | Is aFRR participation worth it for the battery? | H5: Only when the connection is not the binding constraint; where curtailment risk is high, reserved headroom is too expensive | Measured for capacity only (0.6). aFRR adds revenue at 20, 30 and 60 MW. With four hours of energy behind positive reserve its value is highest at 20 MW, against H5; with one hour it is highest at 60 MW |

---

## 5. System architecture, as built

```mermaid
flowchart TB
    subgraph EC["Energy-Charts via datakit, 15 min"]
        GEN["National onshore wind and solar generation"]
        CAP["Installed fleet of each month"]
        DA["Day-ahead price DE-LU"]
    end

    CF["Capacity factors x plant ratings<br/>50 MW wind, 30 MWp PV"]
    MV["Market value per technology<br/>monthly or annual proxy"]
    PREM["Market premium per technology<br/>max(0, AW - market value),<br/>paid as one blended rate"]
    RULE["Negative-price rule of the vintage<br/>EEG § 51"]

    subgraph LAD["Benchmark ladder"]
        B0["B0 no battery"]
        B1["B1 rule: store spill"]
        B2["B2 perfect-foresight LP"]
        B3["B3 rolling LP-MPC<br/>on synthetic forecasts"]
    end

    POI["Plant and safety layer<br/>60 MW connection, SoC limits"]
    SET["Settlement<br/>spot + premium - fee - wear"]

    GEN --> CF
    CAP --> CF
    GEN --> MV
    DA --> MV
    MV --> PREM
    CF --> LAD
    DA --> LAD
    PREM --> LAD
    RULE --> LAD
    LAD --> POI --> SET
    PREM --> SET
    RULE --> SET
```

Not built: NWP-driven generation, a wind and PV forecast layer, intraday prices, a day-ahead schedule
(the reBAP settlement is built, but settles nothing without one), redispatch orders, aFRR
activation and a learned policy. The diagram leaves out aFRR capacity, whose prices enter B2
and B3 only (0.6).

---

## 6. Problem formulation

### 6.1 Plant model

Wind and PV: the national capacity factor of each quarter-hour times the rating (50 MW,
30 MWp), with no power curve, wake model, irradiance model or inverter clipping. Battery:
20 MW / 40 MWh, used between 5 % and 95 % of its energy, 95 % efficient each way, starting at
its minimum, with linear wear of 3 EUR per MWh charged or discharged; no calendar ageing or
rainflow counting. Point of interconnection: a hard export limit of 60 MW. Grid charging is
off.

### 6.2 Linear program (B2 / B3)

An LP with no binary variables: with wear priced, charging and discharging at once never pays.
With aFRR the window gets the reserve terms of 0.6 (`reserve.add_reserve_terms`), and B3's
09:00 bid plan decides whole MW, so it is a mixed-integer program.

```
maximise   Σ_t [ p(t)·e(t) − c_w·(ch(t) + dis(t)) ]·Δt  +  V·soc(T)

p(t) = π_DA(t) + MP(t)·1[premium payable in t] − fee          effective price
subject to, in every quarter-hour t:
  g(t) ≤ ĝ_wind(t) + ĝ_pv(t)                 generation used; the rest is curtailed
  e(t) = g(t) + dis(t) − ch(t),   0 ≤ e(t) ≤ conn
  ch(t) ≤ g(t)                                no grid charging
  soc(t) = soc(t−1) + (η_c·ch(t) − dis(t)/η_d)·Δt,   soc_min ≤ soc(t) ≤ soc_max
  0 ≤ ch(t), dis(t) ≤ P_bat
```

V is 0 unless the terminal value is switched on (0.5). B2 solves this once over the whole
window on the realised premium. B3 solves it every quarter-hour over the next 96
quarter-hours (48 on the synthetic days), with forecasts in place of the future and the
previous month's realised premium, and applies the first step. The settlement (`market.settle`) then pays spot on the
export and the premium on the export where it is payable, and charges the marketing fee and
the wear; imbalance and grid imports are 0 in every table.

**Not implemented: a month-to-date premium accumulator.** It is not needed: the market value
is a national figure one plant cannot move, so nothing couples the month inside the
optimisation. A controller must still estimate the value before its period ends; B3 takes the
previous month's realised rate.

### 6.3 RL formulation: not implemented

The RL work packages are future work (note at the top). They need a day-ahead schedule per
rung, settled at reBAP on real reBAP data. Only then does the imbalance tail, which a
distributional critic or a CVaR objective would target, exist in the model.

---

## 7. Data

| Data | Purpose | Source | Resolution |
|------|---------|--------|-----------|
| National onshore wind feed-in | Wind capacity factor, numerator | Energy-Charts `public_power` | 15 min |
| National solar generation, self-consumption included | PV capacity factor, numerator | Energy-Charts `total_power` | 15 min |
| National solar feed-in to the public grid | PV weight of the market-value proxy | Energy-Charts `public_power` | 15 min |
| Installed onshore wind and Solar DC fleet | Capacity factors, denominators | Energy-Charts `installed_power` | One value per month |
| DE-LU day-ahead price | Revenue and market values | Energy-Charts `price` (Bundesnetzagentur, SMARD.de) | Hourly; 15 min from 1 October 2025 |
| TSO day-ahead forecasts of load, onshore and offshore wind and solar | Inputs of the day-ahead price forecast (0.4) | Energy-Charts `public_power_forecast` | 15 min, averaged to hours |
| German aFRR capacity prices, average and marginal | aFRR bids, awards and payments (0.6) | regelleistung.net yearly result files, 2024 and 2025 | 4-hour products |

The Energy-Charts series are under CC BY 4.0 and read through the repository's `datakit`.
regelleistung.net publishes its files without a licence; they are not redistributed here.
[`reports/SOURCE.md`](reports/SOURCE.md) gives the requests, the credits and a check for
upstream revisions.

**Not used yet:** NWP and reanalysis (DWD ICON-D2/EU, ERA5), turbine power curves, MaStR plant
data, intraday prices, real reBAP and the TSOs' published market values (both on
netztransparenz.de), redispatch measures, balancing energy prices and activation, and
site-level metered generation.

**Validation against aggregate generation: not implemented.** The capacity factors are the
national aggregate, so there is nothing independent to validate them against until a
weather-to-power chain exists.

---

## 8. Baselines and evaluation

| Rung | As built |
|------|--------------|
| **B0** | The same generation without a battery. Curtails only what the connection forces, and sells through negative prices |
| **B1** | Stores what the connection would spill and discharges into headroom; reads no prices. Equals B0 wherever the connection never binds |
| **B2** | Perfect-foresight LP over the whole window, on the realised premium: the ceiling of the ladder |
| **B2 no battery** | B2 with the battery taken out: perfect foresight that can only curtail. Splits B2's gain over B0 into the battery and curtailing at low prices |
| **B3** | Rolling LP-MPC: a 24-hour horizon re-solved every quarter-hour on synthetic forecasts, or with its prices from a day-ahead price forecast issued at noon the day before (0.4), planning on the previous month's realised premium against that month's market value, with no terminal value |
| **RL** | Not implemented (future work) |

**KPIs, as built:** net revenue over the window, split into spot revenue, premium, marketing
fee, wear, imbalance and grid imports (EUR); export and curtailment, chosen and forced (MWh);
constraint violations, 0 in every row; B3's share of the gain from B1 to B2; and with aFRR the
capacity paid, cut and shortfall penalty, the reserve held and not held, and B3's share of B2's
aFRR value. **Not implemented:** daily distributions, quantiles and CVaR, an intraday term and
equivalent full cycles.

**Ablations run:** the connection sweep (0.1), the connection limit's effect (0.2), the
negative-price rule by vintage (0.3), B3's forecast error against a terminal value on
synthetic inputs (0.5), and aFRR on or off, its energy band and its price basis (0.6). **Not
run:** battery size, forecast quality on real data, aFRR activation, grid charging (not
modelled), the wear cost, and the safety layer on or off.

---

## 9. Deliverables

1. A 15-minute German hybrid-plant model with the EEG market premium, computed per
   technology on monthly or annual market values and paid as one blended rate, and the
   negative-price rule of every vintage. *Delivered, with the blended rate as an
   approximation (0.3).* The design's monthly market-value coupling is not needed (6.2).
2. A benchmark ladder B0 to B3 for co-located plant studies. *Delivered.*
3. A distributional RL controller with a connection-capacity safety layer. *Future work.*
4. The battery value decomposition. *Delivered for arbitrage against the connection limit's
   effect, and for the battery against curtailing at low prices; forecast-error management
   needs a schedule.*
5. A connection-sizing sensitivity under the current and previous negative-price regimes.
   *Delivered under the rule of the newest plants only.*
6. A written report suitable for conference submission. *Not written.*

---

## 10. Work packages and roadmap

| WP | Content | Depends on | Output | Status |
|----|---------|-----------|--------|--------|
| WP1 | Weather-to-power chain: NWP ingestion, wind and PV conversion, bias correction | none | `src/model`, validation vs. aggregate | Not built; national capacity factors instead |
| WP2 | Market data pipeline: DA, ID, reBAP, market values, redispatch, balancing | none | `data/processed` | Day-ahead prices, computed market values and aFRR capacity prices only |
| WP3 | Plant model incl. battery, degradation, point of interconnection | WP1 | `src/model` | Built (`plant.py`), with linear wear only |
| WP4 | Settlement: EEG premium with the vintage switch, imbalance, redispatch compensation | WP2 | `src/market` | Built (`market.py`) without redispatch; imbalance settles a committed schedule, which no rung has |
| WP5 | B0 + B1 + **validation gate** against aggregate generation | WP1, WP3, WP4 | Validation report, **gate** | B0 and B1 built; no validation gate |
| WP6 | Probabilistic wind/PV forecast layer with true issue times (shared with Project 03) | WP1 | `src/forecast` | Not built; B3 uses synthetic wind and PV forecasts. A day-ahead price forecast is built (`price_forecast.py`, 0.4) |
| WP7 | LP B2 + B3 rolling MPC | WP3, WP4, WP6 | Strong baseline | Built (`baselines.py`) |
| WP8 | Gymnasium environment + safety layer | WP3, WP6 | `src/envs`, `src/safety` | Future work |
| WP9 | Distributional RL training, seeds | WP8 | Trained policies | Future work |
| WP10 | Evaluation, sizing sweeps, value decomposition, report | WP7, WP9 | `reports/` | Tables in `reports/`; no written report |

---

## 11. Assumptions and limitations

| Dimension | Assumption, as built | Limitation and impact |
|---|---|---|
| **Physical** | 50 MW onshore wind + 30 MWp PV (a DC rating) + a 20 MW / 40 MWh battery behind one 60 MW connection. The battery runs between 5 % and 95 % of its energy at 95 % efficiency each way, starts every window at its minimum, and wears at 3 EUR per MWh of throughput. No grid charging | No power curves, wake losses or inverter clipping: generation is a national factor times the rating. No calendar ageing. Overbuild is (MW wind + MWp PV) / MW connection |
| **Market** | Price-taker on the DE-LU day-ahead price; the EEG market premium, computed per technology and paid as one blended plant rate, under the negative-price rule of the vintage; a marketing fee of 3 EUR/MWh | No intraday trading and no day-ahead schedule, so no imbalance. No § 51a extension. The market values are computed proxies, and the applicable values are tender ceilings (Limitation 9) |
| **Data** | Energy-Charts national generation over the national fleet of each month, for 2024 and 2025 | National profiles are smoother than one site, so curtailment is understated |
| **Regulatory** | The connection as a hard export limit; the § 51 thresholds by vintage, cited to the statute in `market.py` | No redispatch. aFRR as capacity only, under the rules checked for 2024 and 2025 (`afrr_data.RULE_DOCUMENTS`) |

**Limitations, stated plainly:**

1. **The capacity factors are national proxies for one plant.** They are far smoother than a
   single site, so the 60 MW connection never binds and curtailment is understated. Their
   level runs low too, because the national fleet mixes older turbines and rooftop PV with
   new plant. Each month's generation is divided by the fleet at the month's end, so a
   month's factors run low by about half of that month's fleet growth.
2. **PV counts self-consumption.** The PV factor is solar generation including
   self-consumption (Energy-Charts `total_power`) over the DC fleet. Public feed-in leaves
   the self-consumed rooftop output out, so it would understate a fully exporting plant; the
   code uses it only as the PV weight of the market-value proxy
   (`data.market_value_weights`). The self-consumption is Energy-Charts' estimate: its total
   solar is its public solar times one factor per month, so within a month the PV shape is
   that of public feed-in.
3. **The market values are computed proxies.** The premium is legally settled on the values
   the TSOs publish, which the project does not load. `market.market_values` expects the
   proxy to run high, so the premiums computed from it run low; no committed data measures
   the gap.
4. **The settlement approximates the law in two ways.** One blended premium rate per period
   pays every quarter-hour the period's wind/PV mix. The steps a negative-price rule suspends
   hold more PV, so the blend understates what the rule removes: from B0, by 4 % to 107 %
   (0.3). Its effect on B2, and so on the battery's value and on what storage recovers from a
   rule, is not measured. And the rule applies at the step of export, so energy charged while
   the premium is suspended earns it when sold later, whereas § 19 (3) EEG 2023 gives stored
   energy the claim of the step it was generated in. That favours storage.
5. **B3's forecasts are synthetic perturbations of the truth.** Wind and PV forecasts are the
   true values times (1 + σ·AR(1)), with σ = 15 % and ρ = 0.8, clipped at 0. In the ladder
   tables the price forecast is the effective price plus σ times the standard deviation of
   the 2024 day-ahead price times AR(1). One error series serves every issue time, so the
   error does not grow with lead time. B3 knows the current quarter-hour exactly, and its
   premium mask comes from the true prices. In the price-forecast tables (0.4) the price
   forecast and the mask come from a day-ahead forecast issued at noon the day before; the
   wind and PV forecasts stay synthetic there.
6. **The results cover the calendar years 2024 and 2025 only.** B3 runs on 30-day windows:
   two of 2025 without aFRR, and two of 2024 and two of 2025 in the aFRR tables.
7. **B2 is perfect foresight**, so its figures, the battery's value included, are upper
   bounds.
8. **No cost is modelled** for the connection, the battery, or wear beyond the linear rate, so
   the sizing tables show revenue, not an optimum.
9. **The applicable values are tender ceilings, not awards.** PV awards of 2024 and 2025 lay
   well below the PV ceiling (section 13), so a recently awarded PV plant earns a smaller PV
   premium than the recent vintage here. An onshore plant's applicable value is its award
   times a correction factor for its site's yield (§ 36h EEG 2023). Where that factor is above
   1, at a site that yields less than the reference site, a plant awarded near the ceiling
   gets a higher applicable value, and so a higher wind premium, than here. The recent
   vintage's results, in 0.3 and in every other table, rest on these two values.
10. **aFRR is capacity without activation** (0.6). No balancing energy is paid or drawn, the
    bid is a fixed rule and not an optimised price, and B3's aFRR value rests on one forecast
    seed.

### Operational risks and mitigations

| Risk | Mitigation |
|------|-----------|
| No site-level generation data for validation | None yet: national factors, stated as a limitation; site data is the top acquisition priority |
| Price-taker assumption | Reasonable at this plant size; stated explicitly |
| Market values are proxies | Called a proxy in the CLI output, in `reports/SOURCE.md` and here; loading the TSOs' published values would remove the gap |
| MPC may win | A legitimate outcome; the sizing and value-decomposition results do not depend on the controller |
| Regulatory vintage rules are complex and evolving | Encoded as explicit rules with the statute cited in `market.py`, and compared across vintages (0.3) |

---

## 12. Repository structure

One module per concern in `src/hybrid/`, not the full layout that
[`../../templates/project-template/`](../../templates/project-template/) proposes; conventions
in [`../../docs/05-tech-stack.md`](../../docs/05-tech-stack.md). A probabilistic forecast
layer would be shared with [Project 03](../03-probabilistic-forecast-to-bid/); B3 does not use
one yet.

```
src/hybrid/
  config.py      plant, market and run settings
  data.py        Energy-Charts capacity factors and prices, through datakit
  market.py      market values, premium, negative-price rule, settlement
  afrr_data.py   regelleistung.net's aFRR capacity results, mapped onto a window
  reserve.py     the aFRR capacity model: payments, shortfall and the LP's reserve terms
  afrr_rungs.py  B2 and B3 with aFRR
  plant.py       plant physics and safety layer
  baselines.py   B0, B1, B2, B2 no battery and B3; the ladder and its invariant
  synthetic.py   the portfolio showcase's synthetic demo inputs
  price_forecast.py  the day-ahead price forecast B3 can plan on, issued at noon the day before
  tables.py      result tables as CSV
  provenance.py  commit, versions and input hashes of a result
  report.py      the publish set, into reports/
  cli.py         the commands
reports/         the committed result tables and SOURCE.md
tests/           offline tests, the README's results included
```

---

## 13. References

- EEG 2023 `§§ 9, 19, 20 ff., 36h, 51, 100` and Anlage 1; the 2025 Solarspitzengesetz amendments
  (BGBl. 2025 I Nr. 51); `§§ 13a, 14c EnWG` (Redispatch 2.0). `market.py` cites the statute
  texts it implements. The portfolio's
  [`../../docs/01-german-market-regulatory-primer.md`](../../docs/01-german-market-regulatory-primer.md)
  gives the background and states the negative-price rules as `market.py` implements them;
  where any wording differs, section 0.3 and `market.py` hold.
- Bundesnetzagentur: the tender ceilings of
  [2024](https://www.bundesnetzagentur.de/SharedDocs/Pressemitteilungen/DE/2023/20231214_HoechstwerteEE.html)
  (onshore wind 7.35 ct/kWh, ground-mounted solar 7.37 ct/kWh) and
  [2025](https://www.bundesnetzagentur.de/SharedDocs/Pressemitteilungen/DE/2024/20241219_Hoechstwerte.html)
  (7.35 and 6.80 ct/kWh), and the awards of the
  [ground-mounted solar tenders](https://www.bundesnetzagentur.de/DE/Fachthemen/ElektrizitaetundGas/Ausschreibungen/Solaranlagen1/BeendeteAusschreibungen/start.html).
- BDEW, "Hybridparks: Das Beste aus allen Welten", Magazin Zweitausend50, 24.07.2025,
  <https://www.bdew.de/online-magazin-zweitausend50/groesse/hybridparks-energiewende/>: wind,
  PV and storage may share one grid connection point (cable pooling), and since January 2025
  installed capacity may exceed the feed-in limit.
- Energy-Charts (Fraunhofer ISE), <https://api.energy-charts.info>, CC BY 4.0; the day-ahead
  prices are credited to Bundesnetzagentur | SMARD.de.
- netztransparenz.de: the TSOs' published market values and reBAP, not loaded yet.
- aFRR: the yearly capacity result files of <https://www.regelleistung.net>, the MfRRA, the
  prequalification conditions for FCR, aFRR and mFRR, and BNetzA BK6-15-158 and BK6-23-333
  (`afrr_data.RULE_DOCUMENTS` gives versions and dates).
- For the planned weather-to-power chain: Marktstammdatenregister, `pvlib`, open turbine
  power-curve databases, DWD ICON model documentation.
- The hybrid/co-located plant dispatch literature, against which the contribution here is the
  German remuneration mechanics by vintage and the battery value decomposition.

---

## 14. Collaboration

Most valuable contributions: site-level metered generation and schedule/imbalance data from a
German co-located plant, even historical, which would let the model commit and settle a
schedule and validate its generation; and a review of the market-premium settlement by a
direct marketer. Enquiries via the issue tracker.
