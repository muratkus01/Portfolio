# 11. Results in SQL

The report CSVs under `projects/*/reports/` are the results the READMEs quote. `scripts/build_results_db.py` loads every one of them into a local DuckDB file, one table per CSV, so the results can be queried with SQL instead of opened one by one. The file is derived, not committed (`results.duckdb` is in `.gitignore`).

```bash
pip install duckdb        # optional development dependency
python scripts/build_results_db.py   # writes results.duckdb in the repository root
```

Table names are `p01_`, `p02_` or `p03_` for the project, then the path under `reports/` in lower case with underscores: `projects/03-probabilistic-forecast-to-bid/reports/test/forecast_by_stage.csv` becomes `p03_test_forecast_by_stage`. Column names are kept as written in the CSV, so names with spaces or commas are quoted. An unnamed first column is called `label`.

Each query below is run by `tests/test_results_db.py`, which checks that the output printed here is what the query returns now and that the numbers equal an independent pandas computation from the CSVs. Run the queries with `duckdb results.duckdb` or from Python with `duckdb.connect('results.duckdb').execute(sql).df()`.

## 11.1 Monthly capture per household, ranked

The capture ladder of Project 01 stores one column per controller. This takes the deployable one (B3 with numerical-weather-prediction PV, standard-load-profile load and a fitted terminal value) from the two households that were run through the rolling evaluation, stacks them, and ranks every month twice with `RANK() OVER`: against the other months of the same household, and against the other household in the same month. A capture of 100 is the perfect-foresight controller B2, 0 is the rule-based B1.

```sql
WITH m AS (
    SELECT 'H28' AS household, timestamp AS month, "B3 NWP PV, SLP load, fitted TV" AS capture_pct
    FROM p01_rolling_eval_htw_h28_rolling_eval_monthly_capture
    UNION ALL
    SELECT 'H31', timestamp, "B3 NWP PV, SLP load, fitted TV"
    FROM p01_rolling_eval_htw_h31_rolling_eval_monthly_capture
)
SELECT household, month, capture_pct,
       RANK() OVER (PARTITION BY household ORDER BY capture_pct DESC) AS rank_in_household,
       RANK() OVER (PARTITION BY month ORDER BY capture_pct DESC) AS rank_in_month
FROM m
WHERE month BETWEEN '2025-01' AND '2025-06'
ORDER BY household, month
```

```text
household   month  capture_pct  rank_in_household  rank_in_month
      H28 2025-01         85.4                  4              1
      H28 2025-02         53.6                  6              2
      H28 2025-03         79.0                  5              1
      H28 2025-04         94.9                  1              1
      H28 2025-05         89.3                  3              2
      H28 2025-06         91.5                  2              1
      H31 2025-01         69.0                  5              2
      H31 2025-02         57.9                  6              1
      H31 2025-03         77.8                  4              2
      H31 2025-04         89.5                  2              2
      H31 2025-05         89.7                  1              1
      H31 2025-06         89.3                  3              2
```

H28 is best in April (94.9) and worst in February (53.6). February is also the weakest month of H31. H28 beats H31 in four of the six months.

## 11.2 Controller ladder for H28 with the cost difference to B1

`FIRST_VALUE` over the cost ordering gives each controller's distance to the rule-based reference B1. Net cost is the figure the CSV stores; lower is better, B1 has capture 0 and B2 has capture 100.

```sql
SELECT label AS rung,
       "net cost EUR" AS net_cost_eur,
       ROUND("net cost EUR" - FIRST_VALUE("net cost EUR") OVER (ORDER BY "net cost EUR" DESC), 2) AS cost_change_vs_b1_eur,
       "capture of B1->B2 %" AS capture_pct
FROM p01_rolling_eval_htw_h28_rolling_eval_summary
ORDER BY "net cost EUR" DESC
```

```text
                              rung  net_cost_eur  cost_change_vs_b1_eur  capture_pct
                     B1 rule-based     -324.9827                   0.00       0.0000
     B3 NWP PV, SLP load, blend TV     -670.4842                -345.50      88.2074
        B3 NWP PV, SLP load, no TV     -670.8711                -345.89      88.3061
    B3 NWP PV, SLP load, fitted TV     -675.2715                -350.29      89.4296
    B3 perfect PV, SLP load, no TV     -681.8659                -356.88      91.1131
B3 perfect PV, SLP load, fitted TV     -686.3807                -361.40      92.2658
     B3 perfect PV+load, fitted TV     -709.9583                -384.98      98.2852
              B2 perfect foresight     -716.6751                -391.69     100.0000
```

The best deployable B3 variant reaches a capture of 89.4. With perfect load and PV information the capture is 98.3.

## 11.3 Rolling mean of the aFRR capacity price

Project 02 commits one mean aFRR up price per 30-day window, not an hourly series, so the rolling mean runs over the four windows in date order (the current window and the one before it). Each window appears in several tables of different plant sizes with the same price, hence `DISTINCT`.

```sql
WITH windows AS (
    SELECT DISTINCT (window_start_berlin AT TIME ZONE 'Europe/Berlin')::DATE AS window_start,
           afrr_up_price_mean_eur_mw_h AS up_price
    FROM (
        SELECT * FROM p02_afrr_2024_01_01_30d UNION ALL BY NAME SELECT * FROM p02_afrr_2024_07_01_30d
        UNION ALL BY NAME SELECT * FROM p02_afrr_2025_01_01_30d UNION ALL BY NAME SELECT * FROM p02_afrr_2025_07_01_30d
    )
)
SELECT window_start, ROUND(up_price, 2) AS up_price_eur_mw_h,
       ROUND(AVG(up_price) OVER (ORDER BY window_start ROWS BETWEEN 1 PRECEDING AND CURRENT ROW), 2) AS rolling_mean_2
FROM windows
ORDER BY window_start
```

```text
window_start  up_price_eur_mw_h  rolling_mean_2
  2024-01-01               6.26            6.26
  2024-07-01              15.89           11.08
  2025-01-01              12.60           14.25
  2025-07-01              14.59           13.60
```

The two 2024 windows differ by a factor of 2.5 (6.26 in January, 15.89 in July); the two 2025 windows are closer (12.60 and 14.59).

## 11.4 Dispatch ladder for January 2025 with the gain over B0

One 30-day window of Project 02 (50 MW wind, 30 MW PV, 20 MW battery, 60 MW grid connection). The window function turns net revenue into the gain over the no-battery case B0.

```sql
SELECT rung,
       ROUND(net_revenue_eur) AS net_revenue_eur,
       ROUND(net_revenue_eur - FIRST_VALUE(net_revenue_eur) OVER (ORDER BY rung)) AS gain_vs_b0_eur
FROM p02_ladder_2025_01_01_30d
ORDER BY rung
```

```text
                    rung  net_revenue_eur  gain_vs_b0_eur
           B0 no battery         909588.0             0.0
B1 curtailment avoidance         909588.0             0.0
    B2 perfect foresight        1001511.0         91924.0
          B3 rolling MPC         996131.0         86544.0
```

B0 and B1 earn the same here, so the curtailment-avoidance rule adds nothing in January. The rolling MPC B3 earns 86,544 EUR over B0, the perfect-foresight ceiling B2 91,924 EUR.

## 11.5 Value of aFRR for the perfect-foresight plant, full year 2025

A self-join written as conditional aggregation: the same plant and rung with and without the aFRR market. Only B2 is shown, so the figure is an upper bound on what a real controller could earn from aFRR.

```sql
SELECT conn_mw, ROUND(overbuild, 2) AS overbuild, rung,
       ROUND(MAX(net_revenue_eur) FILTER (WHERE afrr = 'on')) AS with_afrr_eur,
       ROUND(MAX(net_revenue_eur) FILTER (WHERE afrr = 'off')) AS without_afrr_eur,
       ROUND(MAX(net_revenue_eur) FILTER (WHERE afrr = 'on') - MAX(net_revenue_eur) FILTER (WHERE afrr = 'off')) AS afrr_gain_eur
FROM p02_afrr_2025_fast
WHERE rung LIKE 'B2%'
GROUP BY conn_mw, ROUND(overbuild, 2), rung
ORDER BY conn_mw
```

```text
 conn_mw  overbuild                 rung  with_afrr_eur  without_afrr_eur  afrr_gain_eur
    20.0       4.00 B2 perfect foresight      9812755.0         8770817.0      1041938.0
    30.0       2.67 B2 perfect foresight     10108010.0         9089571.0      1018439.0
    60.0       1.33 B2 perfect foresight     10137338.0         9134605.0      1002733.0
```

The aFRR gain is about 1.0 million EUR a year and falls slightly as the connection grows from 20 to 60 MW.

## 11.6 Pinball loss per forecast rung and lead time

Project 03's test split, one row per rung and forecast stage (DA is day-ahead, ID-12h to ID-0.5h are intraday updates). The three F3 seeds are averaged into one group. `RANK() OVER (PARTITION BY stage)` orders the rungs inside each stage, and `FIRST_VALUE` over a CASE ordering puts F0 climatology first to give the difference to it. Lower pinball is better.

```sql
SELECT stage, CASE WHEN rung LIKE 'F3%' THEN 'F3 learned' ELSE rung END AS rung_group,
       ROUND(AVG(pinball), 4) AS pinball,
       RANK() OVER (PARTITION BY stage ORDER BY AVG(pinball)) AS rank_in_stage,
       ROUND(AVG(pinball) - FIRST_VALUE(AVG(pinball)) OVER (PARTITION BY stage ORDER BY CASE WHEN rung_group = 'F0 climatology' THEN 0 ELSE 1 END), 4) AS vs_f0
FROM p03_test_forecast_by_stage
GROUP BY stage, rung_group
ORDER BY CASE stage WHEN 'DA' THEN 0 WHEN 'ID-12h' THEN 1 WHEN 'ID-6h' THEN 2 WHEN 'ID-2h' THEN 3 ELSE 4 END, rank_in_stage
```

```text
  stage         rung_group  pinball  rank_in_stage   vs_f0
     DA    F4 TSO forecast   1.5579              1 -5.7312
     DA         F3 learned   2.4083              2 -4.8808
     DA F2 linear quantile   3.1626              3 -4.1265
     DA     F0 climatology   7.2891              4  0.0000
     DA     F1 persistence   7.7139              5  0.4248
 ID-12h    F4 TSO forecast   1.1255              1 -6.1636
 ID-12h         F3 learned   1.9743              2 -5.3148
 ID-12h F2 linear quantile   2.9239              3 -4.3652
 ID-12h     F1 persistence   6.5253              4 -0.7638
 ID-12h     F0 climatology   7.2891              5  0.0000
  ID-6h    F4 TSO forecast   1.1255              1 -6.1636
  ID-6h         F3 learned   1.9629              2 -5.3262
  ID-6h F2 linear quantile   2.7945              3 -4.4946
  ID-6h     F1 persistence   4.8606              4 -2.4285
  ID-6h     F0 climatology   7.2891              5  0.0000
  ID-2h    F4 TSO forecast   0.8230              1 -6.4661
  ID-2h         F3 learned   1.7523              2 -5.5368
  ID-2h F2 linear quantile   2.0906              3 -5.1985
  ID-2h     F1 persistence   2.9760              4 -4.3131
  ID-2h     F0 climatology   7.2891              5  0.0000
ID-0.5h    F4 TSO forecast   0.8230              1 -6.4661
ID-0.5h         F3 learned   1.3336              2 -5.9555
ID-0.5h F2 linear quantile   1.3771              3 -5.9120
ID-0.5h     F1 persistence   2.0162              4 -5.2729
ID-0.5h     F0 climatology   7.2891              5  0.0000
```

Every learned or linear rung beats climatology at every stage; persistence (F1) is worse than climatology day-ahead and gains ground as the lead time shrinks. F4 is the TSO forecast rung.

## 11.7 Validation against test for the day-ahead stage

The test window was frozen before the models were fitted. Joining the two forecast tables shows how far each rung moves between the validation and the test split.

```sql
SELECT t.rung, ROUND(v.pinball, 4) AS validation_pinball, ROUND(t.pinball, 4) AS test_pinball,
       ROUND(t.pinball - v.pinball, 4) AS shift
FROM p03_test_forecast_by_stage t JOIN p03_validation_forecast_by_stage v USING (rung, stage)
WHERE stage = 'DA'
ORDER BY t.rung
```

```text
              rung  validation_pinball  test_pinball   shift
    F0 climatology              8.1875        7.2891 -0.8984
    F1 persistence              8.1903        7.7139 -0.4764
F2 linear quantile              3.0303        3.1626  0.1323
         F3 seed 0              2.5484        2.4137 -0.1347
         F3 seed 1              2.5451        2.4009 -0.1442
         F3 seed 2              2.5490        2.4104 -0.1386
   F4 TSO forecast              1.4256        1.5579  0.1323
```

The rung order is identical on both splits; the shifts are small next to the gap between climatology and the learned rungs.
