# Project 04 · Grid Battery: from Price Forecast to Euro

> **Status: day-ahead forecast, group bids and intraday trading are built (work packages 1 to 3 of 6).** Schedules can be bid in quarter-hours, as the auction has traded them since October 2025. Still open: planning on scenarios after the auction. All results are for the validation year 2025. The test year 2026 is downloaded into separate folders and has not been evaluated. The plan is in [docs/12](../../docs/12-plan-projects-04-05.md).

**In short.** A 10 MW / 20 MWh battery bids into the day-ahead auction at 12:00 on the day before, using only what is known by then, and may trade intraday afterwards. All shares are of the day-ahead revenue that perfect price knowledge would have earned in 2025.

- **How the battery bids matters more than which forecast it uses.** With fixed volumes on the best forecast it earns 93.6 %. Offering four alternative schedules, of which the auction executes at most one, raises that to 96.2 %, and 24 schedules raise it to 98.0 %.
- **A better forecast is worth less once the bids react to the price.** With fixed volumes, weather forecasts and averaging two models add 19,909 EUR over the plain linear regression. With 24 schedules they add 2,928 EUR (95 % interval 447 to 5,728 EUR).
- **With many schedules the forecast is hardly needed at all.** Offering the best schedules of the last 24 days, without any forecast, earns 98.0 %. The forecast's lead over that is 571 EUR, and the interval includes zero (-2,944 to 4,152 EUR). With four schedules the lead is 18,757 EUR (12,959 to 25,098 EUR).
- **Intraday trading added 60,935 EUR in 2025 (95 % interval 29,241 to 99,704 EUR), but only until September.** Since October 2025 the auction trades quarter-hours itself, and the same rule lost 8,269 EUR in those three months.
- **Bidding in quarter-hours is worth more than intraday trading now.** From October to December 2025 it added 13,072 EUR with 24 schedules (95 % interval 5,557 to 22,334 EUR) and 16,392 EUR with fixed volumes (9,561 to 25,394 EUR). Intraday trading on top showed no reliable gain.
- **An uncalibrated intraday forecast shows no gain** (-18,160 EUR, interval -71,189 to 45,664 EUR), although perfect knowledge would have added 804,562 EUR.
- **LightGBM alone does not beat the linear regression** in euro. The plain mean of the two weather models had the highest revenue with fixed volumes.
- **The raw quantile forecast was too narrow** (18.2 % of hours below its 10 % quantile). After recalibration on past errors it is 12.0 %.

## 1. Which forecast: fixed volumes

Validation year 2025, 365 delivery days, net revenue after wear ([`battery_value.csv`](reports/validation_2025/battery_value.csv), [`forecast_accuracy.csv`](reports/validation_2025/forecast_accuracy.csv)):

| Price forecast | Known at 12:00 on D-1 | Mean absolute error EUR/MWh | Rank correlation within the day | Net revenue EUR | Share of perfect knowledge |
|---|---|---:|---:|---:|---:|
| Last week | yes | 32.83 | 0.789 | 665,822 | 86.5 % |
| Linear | yes | 22.56 | 0.861 | 700,351 | 91.0 % |
| LightGBM | yes | 23.52 | 0.848 | 689,734 | 89.6 % |
| Linear with weather | yes | 17.05 | 0.904 | 713,491 | 92.7 % |
| LightGBM with weather | yes | 16.06 | 0.895 | 702,202 | 91.2 % |
| Mean of both with weather | yes | 15.33 | 0.910 | 720,260 | 93.6 % |
| LightGBM with TSO wind and PV | no | 15.01 | 0.933 | 731,585 | 95.0 % |
| Realised price | no | 0.00 | 1.000 | 769,704 | 100.0 % |

Difference to the linear regression on the same days, with a 95 % interval from a bootstrap over weekly blocks ([`paired_differences.csv`](reports/validation_2025/paired_differences.csv)):

| Price forecast | Difference EUR | 95 % interval |
|---|---:|---|
| Last week | -34,529 | -49,714 to -20,118 |
| LightGBM | -10,617 | -20,276 to -1,683 |
| Linear with weather | 13,140 | 4,164 to 21,104 |
| LightGBM with weather | 1,851 | -5,879 to 10,184 |
| Mean of both with weather | 19,909 | 13,185 to 27,163 |
| LightGBM with TSO wind and PV | 31,234 | 22,258 to 40,817 |

The transmission system operators' (TSO) wind and PV forecast is due at 18:00, six hours after the auction closes. It is a reference for what better wind and PV information would be worth, not a candidate.

[Project 02](../02-utility-hybrid-plant-dispatch/) reports 19.5 to 71.0 % for its forecasts known at the gate. That is the gain over a rule-based battery in a hybrid plant, over two windows of 30 days. This project divides whole revenues over a year. The two percentages cannot be compared.

## 2. How to bid: several schedules, one executed

With fixed volumes the battery trades its plan whatever the price turns out to be. EPEX SPOT also takes block orders that react to the price. Its [trading brochure of December 2024](https://epexspot.com/sites/default/files/2024-12/_Trading%20brochure%202024%20December%20%281%29.pdf) describes exclusive blocks, a group of which at most one is executed, linked blocks, and "Exclusive Links", which combine the two. That allows a battery to offer several day schedules, each with its purchases and sales tied together. The auction maximises economic surplus, so it executes the schedule that earns most at the realised prices, or none if all would lose money.

Share of perfect knowledge by the number of schedules offered ([`bids.csv`](reports/validation_2025/bids.csv)):

| Schedules built on | Fixed volumes | 1 | 2 | 4 | 8 | 16 | 24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Last week | 86.5 % | 87.3 % | 88.2 % | 92.0 % | 93.5 % | 94.8 % | 95.3 % |
| Linear | 91.0 % | 91.3 % | 94.2 % | 96.0 % | 96.9 % | 97.4 % | 97.7 % |
| Linear with weather | 92.7 % | 92.7 % | 94.6 % | 96.2 % | 97.2 % | 97.8 % | 98.2 % |
| Mean of both with weather | 93.6 % | 93.3 % | 94.8 % | 96.2 % | 97.1 % | 97.8 % | 98.0 % |
| No forecast: best schedules of the last days | n/a | 84.5 % | 89.3 % | 93.7 % | 96.5 % | 97.6 % | 98.0 % |

For the mean of both weather models: the gain over fixed volumes on the same forecast ([`bids_against_fixed_volumes.csv`](reports/validation_2025/bids_against_fixed_volumes.csv)), and what is left of its lead over the linear regression when both bid the same way ([`bids_by_forecast.csv`](reports/validation_2025/bids_by_forecast.csv)):

| Schedules | Gain over fixed volumes EUR | 95 % interval | Lead over linear EUR | 95 % interval |
|---:|---:|---|---:|---|
| 1 | -2,317 | -5,680 to 1,101 | 14,871 | 7,855 to 22,308 |
| 2 | 9,344 | 5,789 to 13,364 | 4,176 | -198 to 8,470 |
| 4 | 19,823 | 15,273 to 24,789 | 1,526 | -2,111 to 5,266 |
| 8 | 27,345 | 21,792 to 33,409 | 1,929 | -1,103 to 5,340 |
| 16 | 32,578 | 25,905 to 40,275 | 3,436 | 599 to 6,458 |
| 24 | 34,288 | 27,485 to 42,044 | 2,928 | 447 to 5,728 |

**Is a forecast needed?** The last row of the first table is a control: it offers the best schedules of the most recent days, latest first, and uses no forecast at all. The forecast's lead over it ([`bids_against_no_forecast.csv`](reports/validation_2025/bids_against_no_forecast.csv)):

| Schedules | Forecast's lead over no forecast EUR | 95 % interval |
|---:|---:|---|
| 1 | 67,594 | 53,572 to 84,302 |
| 2 | 42,473 | 33,358 to 51,942 |
| 4 | 18,757 | 12,959 to 25,098 |
| 8 | 4,472 | 819 to 8,311 |
| 16 | 1,374 | -1,884 to 4,782 |
| 24 | 571 | -2,944 to 4,152 |

The auction itself finds the right schedule once enough of them are offered. A price forecast earns its keep only where few can be offered. This has a consequence for the next work packages: for a battery that may bid this way, little day-ahead revenue is left to win, so further value has to come from other markets.

**A single schedule gains nothing reliable**, even though it is chosen on scenarios and may be rejected. That fits the argument in the plan: scenarios pay only where a decision can still react to the price. With one schedule the only reaction is to stay out, and few days lose money.

**How the schedules are chosen.** The forecast plus the errors of each of the last 90 days gives 90 price scenarios for the day. Each scenario has a best schedule. The group is filled one by one, each time with the schedule that adds most to the mean revenue over all scenarios. The 90 days were set before any result was seen.

## 3. After the auction: intraday trading

The auction leaves a position per hour. Every hour until midnight the battery plans the rest of the day again, now in quarter-hours, and trades the difference to that position. Each trade is paid the intraday index ID AEP of its quarter-hour, less a half-spread of 3 EUR/MWh (Project 03's value). Starting from the 24 schedules of section 2, year 2025 ([`intraday.csv`](reports/validation_2025/intraday.csv), [`intraday_against_auction_only.csv`](reports/validation_2025/intraday_against_auction_only.csv)):

| Intraday forecast | Net revenue EUR | Gain EUR | 95 % interval | Traded MWh | Cycles per day |
|---|---:|---:|---|---:|---:|
| No intraday trading | 754,548 | n/a | n/a | 0 | 1.67 |
| Day-ahead price, no intraday forecast | 754,319 | -229 | -7,468 to 7,215 | 1,514 | 1.66 |
| Raw quarter-hour pattern | 736,388 | -18,160 | -71,189 to 45,664 | 24,456 | 2.43 |
| Calibrated quarter-hour pattern | 815,483 | 60,935 | 29,241 to 99,704 | 16,975 | 2.15 |
| Calibrated pattern and last deviation | 812,601 | 58,053 | 26,166 to 96,706 | 18,009 | 2.16 |
| The same, coming hour's index seen | 1,153,565 | 399,017 | 336,321 to 464,863 | 39,101 | 3.02 |
| Realised index, whole day | 1,559,109 | 804,562 | 708,568 to 915,388 | 42,005 | 3.34 |

- **Day-ahead price** is the control: the battery re-plans, but expects intraday prices equal to the auction's. That earns nothing.
- **Raw pattern** adds the mean difference between the index and the auction price for the same quarter-hour over 28 past days. A few price spikes dominate that mean, the plan expects far more than follows, and the battery trades on noise.
- **Calibrated pattern** clips the spikes and scales the pattern by what it was worth in 2024.
- **Last deviation** adds how far the index of the last hour was from the pattern. It brings nothing on top (-2,882 EUR, 95 % interval -11,494 to 6,028 EUR, [`intraday_against_calibrated_pattern.csv`](reports/validation_2025/intraday_against_calibrated_pattern.csv)).
- **Coming hour's index seen** shows how much depends on one assumption. The rows above decide one hour ahead without seeing the price they will get. A trader does see prices while trading. This row is too generous, because the index also contains trades made after the decision. A real desk probably lies somewhere between 60,935 and 399,017 EUR, and this data cannot say where.

**The gain ended in October 2025.** Since 1 October 2025 the day-ahead auction itself trades quarter-hours. Gain of the calibrated pattern before and after ([`intraday_by_period.csv`](reports/validation_2025/intraday_by_period.csv)):

| Period 2025 | Days | Gain EUR | 95 % interval |
|---|---:|---:|---|
| January to September | 273 | 69,204 | 40,546 to 104,259 |
| October to December | 92 | -8,269 | -13,682 to -3,255 |

Season is part of the reason, but not all of it. For a battery without an auction position, the pattern added 172 EUR per day to the control in October to December 2024 and -50 EUR per day in the same months of 2025 ([`intraday_same_months.csv`](reports/validation_2025/intraday_same_months.csv); 2024 is the year the pattern was calibrated on, so its figure is flattered). The likely cause is the auction: it can now price the shape within the hour that only intraday trading could sell before. One quarter is too short to prove that.

The yearly gain therefore says little about today's market. Section 4 bids in quarter-hours and measures intraday prices against the quarter-hourly auction price.

**Costs decide.** The same rule at other half-spreads ([`intraday_half_spread.csv`](reports/validation_2025/intraday_half_spread.csv)):

| Half-spread EUR/MWh | Gain EUR | 95 % interval | Traded MWh |
|---:|---:|---|---:|
| 0.0 | 107,207 | 70,859 to 148,400 | 27,382 |
| 1.5 | 78,899 | 44,842 to 117,418 | 21,520 |
| 3.0 | 60,935 | 29,241 to 99,704 | 16,975 |
| 5.0 | 44,444 | 14,912 to 82,793 | 12,037 |
| 10.0 | 20,091 | -2,807 to 53,308 | 5,200 |
| 15.0 | 14,007 | -4,155 to 41,626 | 2,159 |

**Is the auction needed?** The calibrated pattern on different auction positions ([`intraday_by_auction.csv`](reports/validation_2025/intraday_by_auction.csv)):

| Auction position | Without intraday EUR | With intraday EUR | Lead over no auction EUR | 95 % interval |
|---|---:|---:|---:|---|
| Fixed volumes | 720,260 | 788,485 | -6,711 | -119,284 to 91,064 |
| 4 schedules | 740,083 | 804,213 | 9,017 | -105,283 to 109,562 |
| 24 schedules | 754,548 | 815,483 | 20,287 | -92,539 to 119,350 |
| No auction | 0 | 795,196 | n/a | n/a |

Trading only intraday earns about as much on average, but the intervals are wide. It also assumes that 10 MW can always be traded at the index, which matters most for the battery that has no auction position.

## 4. Quarter-hours since October 2025

Since 1 October 2025 the auction trades quarter-hours. Over the 92 days to the end of the year, perfect knowledge would have earned 126,703 EUR with hourly schedules and 157,940 EUR with quarter-hourly ones ([`quarters_perfect_knowledge.csv`](reports/validation_2025/quarters_perfect_knowledge.csv)). The hourly forecast is kept, the mean of both weather models. What is new is a forecast of the shape within the hour. Share of the 157,940 EUR by the number of schedules offered ([`quarters_bids.csv`](reports/validation_2025/quarters_bids.csv)):

| Shape within the hour | Fixed volumes | 1 | 2 | 4 | 8 | 16 | 24 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hourly schedules | 69.8 % | 68.4 % | 70.8 % | 73.9 % | 75.3 % | 76.7 % | 77.0 % |
| None | 69.4 % | 68.5 % | 74.1 % | 77.3 % | 80.1 % | 82.2 % | 82.8 % |
| Intraday index's pattern | 74.4 % | 74.1 % | 75.2 % | 79.0 % | 80.9 % | 82.7 % | 83.1 % |
| Auction's own last days | 75.5 % | 75.8 % | 76.7 % | 79.6 % | 80.6 % | 82.1 % | 82.9 % |
| Slope of the hourly prices | 80.2 % | 80.0 % | 81.0 % | 82.6 % | 84.1 % | 84.7 % | 85.3 % |
| Realised shape | 88.9 % | 88.7 % | 88.8 % | 90.9 % | 91.6 % | 92.2 % | 92.9 % |
| No forecast: best schedules of the last days | n/a | 68.7 % | 75.9 % | 80.1 % | 84.7 % | 85.6 % | 86.2 % |

- **Hourly schedules** are those of section 2 on the same days. **None** plans in quarter-hours, but its price forecast is flat within the hour.
- **Intraday index's pattern** and **auction's own last days** are mean shapes of past days.
- **Slope of the hourly prices** uses that prices which rise from hour to hour also rise within the hour. Its forecast has a correlation of 0.77 with the realised shape, against 0.64 for the auction's own last days ([`quarters_shape_accuracy.csv`](reports/validation_2025/quarters_shape_accuracy.csv)). Each price scenario gets the shape that belongs to its own hourly prices.
- **Realised shape** knows the shape but not the hourly prices, as a reference.

For the slope method: the gain over hourly schedules ([`quarters_against_hours.csv`](reports/validation_2025/quarters_against_hours.csv)), and the lead over the control without a forecast ([`quarters_against_no_forecast.csv`](reports/validation_2025/quarters_against_no_forecast.csv)):

| Schedules | Gain over hourly schedules EUR | 95 % interval | Lead over no forecast EUR | 95 % interval |
|---:|---:|---|---:|---|
| Fixed volumes | 16,392 | 9,561 to 25,394 | n/a | n/a |
| 1 | 18,378 | 11,511 to 26,904 | 17,908 | 9,928 to 26,635 |
| 2 | 16,110 | 9,453 to 24,659 | 7,945 | 4,592 to 11,289 |
| 4 | 13,775 | 5,981 to 23,111 | 4,007 | 833 to 7,651 |
| 8 | 13,890 | 6,770 to 22,912 | -991 | -4,160 to 1,918 |
| 16 | 12,630 | 4,734 to 22,109 | -1,510 | -4,182 to 865 |
| 24 | 13,072 | 5,557 to 22,334 | -1,416 | -4,175 to 1,166 |

**Why scenarios have to be coherent.** The mean shapes were tried first. With eight or more schedules they earned less than the control without any forecast. Their scenarios combine the hourly level of one day with the shape of another, and no real day looks like that. The slope method was added after that result, on the same 92 days, so its advantage still has to be confirmed on the test year.

**Intraday trading adds nothing reliable any more.** The rules of section 3, now measured against the quarter-hourly auction price, after 24 schedules of the slope method ([`quarters_intraday_against_auction_only.csv`](reports/validation_2025/quarters_intraday_against_auction_only.csv)):

| Intraday forecast | Gain EUR | 95 % interval | Traded MWh |
|---|---:|---|---:|
| Day-ahead price, no intraday forecast | -183 | -6,619 to 5,225 | 2,529 |
| Calibrated quarter-hour pattern | -5,141 | -13,593 to 2,406 | 3,242 |
| Calibrated pattern and last deviation | -4,042 | -11,353 to 2,977 | 3,784 |
| The same, coming hour's index seen | 68,201 | 51,729 to 87,618 | 9,208 |
| Realised index, whole day | 134,278 | 110,333 to 163,382 | 9,380 |

The pattern starts over on 1 October and needs 28 days, so it is empty for most of October. Whether intraday trading pays now depends on what a trader sees while trading, which an index cannot show.

## 5. How uncertain the forecast is

Share of 2025's hours at or below the quantile; a calibrated forecast shows 10, 50 and 90 % ([`quantiles.csv`](reports/validation_2025/quantiles.csv)):

| Method | 10 % quantile | 50 % quantile | 90 % quantile | Mean pinball loss EUR/MWh |
|---|---:|---:|---:|---:|
| LightGBM quantiles, raw | 18.2 % | 48.6 % | 79.7 % | 6.08 |
| LightGBM quantiles, recalibrated | 12.0 % | 55.5 % | 90.9 % | 5.85 |
| Past errors of the linear model with weather | 12.4 % | 55.7 % | 90.4 % | 6.61 |
| Past errors of the mean of both | 12.1 % | 55.7 % | 90.9 % | 6.01 |

Recalibration shifts each quantile, per hour of the day, by what would have made it right over the last 90 days. The upper quantiles are now close to their target. The lower and middle ones still lie a little too high.

## 6. Method

- **Forecast.** Prices of D-1 and D-7, the TSO load forecast and the calendar come from Project 02. Wind, radiation and temperature forecasts for D come from Open-Meteo's archive of past model runs through Project 03's loader. Each hour reads the newest run that was already published at 12:00 on D-1, with six hours allowed for publication.
- **Training.** The models are refitted each month on all earlier delivery days since February 2024, when the weather archive begins. The LightGBM settings are Project 02's and were not tuned.
- **Battery.** 95 % efficiency each way, state of charge between 5 and 95 %, 3 EUR wear per MWh charged and discharged. A mixed-integer programme plans hourly volumes per day. The battery starts and ends each day empty.
- **Intraday.** Trades for an hour are decided one hour before it starts. The day's auction prices are known by then, and so is the index of every quarter-hour that has ended. The pattern uses days up to D-2. Clipping limits and scaling factors are fitted on 2024 and stay fixed.
- **Settlement.** Every executed schedule is paid at the realised hourly price. Since 1 October 2025 the auction trades quarter-hours. Hourly schedules are then paid the mean of the four, which is what a constant hourly volume earns; quarter-hourly schedules are paid each quarter-hour's price.

## 7. Checks

- Tests corrupt everything published after the gate and require the features, the calibration and the offered schedules to stay the same. Two of them also show that the check can fail.
- The quarter-hour forecast gets the same test: prices from the delivery day on and the index from the day before on are corrupted, and forecast and scenarios have to stay the same.
- The same is done for intraday trading: the index is corrupted from the moment of a decision on, and every plan made up to then has to stay the same.
- Every offered schedule can be delivered in full, and the battery always delivers its position after intraday trades, so nothing is left for imbalance settlement.
- The plan is compared with a hand calculation and with every schedule on a grid. No bid may earn more than perfect knowledge.
- Every table in this README is compared with the committed ones. The bid tables follow from one table of daily revenues ([`bids_daily_net_revenue_eur.csv`](reports/validation_2025/bids_daily_net_revenue_eur.csv)).

## 8. Limits

- **2025 is the validation year.** The choice between forecasts was made on it, so its figures are not a final result. The calibrated pattern was added after the raw one had lost money on 2025. Its numbers were fitted on 2024 only, but the idea was not blind.
- **The quarter-hour results rest on 92 days**, all in autumn and winter.
- **Intraday prices are an index.** ID AEP is an average over trades. The model assumes that the battery's full power can be traded at it, plus or minus the half-spread, without moving the price. No open order book data was found to test this.
- **The number of schedules is a parameter.** The brochure gives no maximum for a group, and I have not found the exchange's current limit, nor its block rules for quarter-hours. The gain with fixed volumes does not depend on them. The table shows the result for small groups for that reason.
- **The auction may reject a block that is in the money**, because one price must clear every order. This is not modelled and makes the bids look better than they would be. Fixed volumes do not carry that risk.
- **Intraday trading wears the battery more:** 2.15 full cycles per day instead of 1.67. The 3 EUR/MWh wear cost is Project 02's assumption; a sweep follows in work package 5.
- The battery is a price taker and always available. Volumes are not rounded to the exchange's 0.1 MW step. aFRR follows in work package 4.
- Emptying the battery every midnight costs little: a yearly plan without that rule earns at most 771,114 EUR under perfect knowledge ([`run.json`](reports/validation_2025/run.json)).
- Network charges, taxes and the marketing fee are not included.

## 9. Run it

```bash
pip install -e "projects/02-utility-hybrid-plant-dispatch" -e "projects/03-probabilistic-forecast-to-bid"
pip install -e "projects/04-battery-multi-market[forecast]"
python -m bessbid.cli ladder       # section 1; downloads prices and weather on the first run
python -m bessbid.cli bids         # section 2; a few minutes
python -m bessbid.cli intraday     # section 3; a few minutes, needs ID AEP (see below)
python -m bessbid.cli quarters     # section 4; about two minutes, needs ID AEP too
python -m bessbid.cli quantiles    # section 5
pytest projects/04-battery-multi-market/tests -q
```

Data: Energy-Charts (Fraunhofer ISE) and Open-Meteo, both CC BY 4.0. ID AEP comes from netztransparenz.de. No open licence was found for it, so it is not in the repository; [its `SOURCE.md`](data/raw/netztransparenz/SOURCE.md) says where to download it.
