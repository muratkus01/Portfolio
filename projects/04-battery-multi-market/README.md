# Project 04 · Grid Battery: from Price Forecast to Euro

> **Status: work package 1 of 6 is built.** It covers the day-ahead market on the validation year 2025. The test year 2026 has not been read. The plan is in [docs/12](../../docs/12-plan-projects-04-05.md).

**In short.** A 10 MW / 20 MWh battery plans its day-ahead schedule at 12:00 on the day before, on a price forecast that uses only what is known by then.

- The best forecast, a linear regression with weather forecasts, earns **92.7 %** of what perfect price knowledge would have earned in 2025.
- **Weather forecasts are worth 13,140 EUR** over the same model without them, for the year (95 % interval 4,164 to 21,104 EUR).
- **LightGBM does not beat the linear regression** in euro, although with weather its mean absolute error is lower (16.06 against 17.05 EUR/MWh). The linear model orders the hours of a day slightly better, and a battery earns from the order.
- **Repeating last week's prices already earns 86.5 %.** Forecasting decides over the last part of the revenue, not over most of it.
- **The quantile forecast is too narrow**: 18.2 % of hours fall below its 10 % quantile and 20.3 % above its 90 % quantile. It has to be recalibrated before any bid may rest on it.

## 1. Result

Validation year 2025, 365 delivery days, net revenue after wear ([`battery_value.csv`](reports/validation_2025/battery_value.csv), [`forecast_accuracy.csv`](reports/validation_2025/forecast_accuracy.csv)):

| Price forecast | Known at 12:00 on D-1 | Mean absolute error EUR/MWh | Rank correlation within the day | Net revenue EUR | Share of perfect knowledge |
|---|---|---:|---:|---:|---:|
| Last week | yes | 32.83 | 0.789 | 665,565 | 86.5 % |
| Linear | yes | 22.56 | 0.861 | 700,351 | 91.0 % |
| LightGBM | yes | 23.52 | 0.848 | 689,735 | 89.6 % |
| Linear with weather | yes | 17.05 | 0.904 | 713,491 | 92.7 % |
| LightGBM with weather | yes | 16.06 | 0.895 | 702,202 | 91.2 % |
| LightGBM with TSO wind and PV | no | 15.01 | 0.933 | 731,585 | 95.0 % |
| Realised price | no | 0.00 | 1.000 | 769,704 | 100.0 % |

Difference to the linear regression on the same days, with a 95 % interval from a bootstrap over weekly blocks ([`paired_differences.csv`](reports/validation_2025/paired_differences.csv)):

| Price forecast | Difference EUR | 95 % interval |
|---|---:|---|
| Last week | -34,786 | -49,963 to -20,397 |
| LightGBM | -10,616 | -20,274 to -1,683 |
| Linear with weather | 13,140 | 4,164 to 21,104 |
| LightGBM with weather | 1,851 | -5,879 to 10,184 |
| LightGBM with TSO wind and PV | 31,234 | 22,258 to 40,817 |

The transmission system operators' (TSO) wind and PV forecast is due at 18:00, six hours after the auction closes. It is a reference for what better wind and PV information would be worth, not a candidate.

### Why Project 02's figures look so different

[Project 02](../02-utility-hybrid-plant-dispatch/) reports 19.5 to 71.0 % for its forecasts known at the gate. Its measure is the gain over a rule-based battery in a hybrid plant, over two windows of 30 days. This project divides the whole revenue of a standalone battery by the whole revenue under perfect knowledge, over a year. The two percentages cannot be compared.

## 2. Method

- **Forecast.** Prices of D-1 and D-7, the TSO load forecast and the calendar come from Project 02. Wind, radiation and temperature forecasts for D come from Open-Meteo's archive of past model runs through Project 03's loader. Each hour reads the newest run that was already published at 12:00 on D-1, with six hours allowed for publication.
- **Training.** The models are refitted each month on all earlier delivery days since February 2024, when the weather archive begins. The LightGBM settings are Project 02's and were not tuned.
- **Battery.** 95 % efficiency each way, state of charge between 5 and 95 %, 3 EUR wear per MWh charged and discharged. A mixed-integer programme plans fixed hourly volumes per day. The battery starts and ends each day empty.
- **Settlement.** Every plan is paid at the realised hourly price. Since 1 October 2025 the auction trades quarter-hours; the project then uses the mean of the four, which is what a constant hourly volume is paid.

Only the forecast differs between the rows of the table, so the differences are its value.

## 3. Checks

- A test corrupts everything published after the gate and requires the features to stay the same. A second test shows that this check fails for the TSO reference, as it should.
- The plan is compared with a hand calculation and with every schedule on a grid.
- No forecast may earn more than the realised price.
- Every number in this README is compared with the committed tables.

## 4. Limits

- 2025 is the validation year. The choice between forecasts was made on it, so its figures are not a final result.
- The battery is a price taker, always available, and trades in one market. Intraday, aFRR and price-dependent bids follow in work packages 2 to 4.
- Emptying the battery every midnight costs little: a yearly plan without that rule earns at most 771,114 EUR under perfect knowledge ([`run.json`](reports/validation_2025/run.json)).
- Network charges, taxes and the marketing fee are not included.

## 5. Run it

```bash
pip install -e "projects/02-utility-hybrid-plant-dispatch" -e "projects/03-probabilistic-forecast-to-bid"
pip install -e "projects/04-battery-multi-market[forecast]"
python -m bessbid.cli ladder       # downloads prices and weather on the first run
pytest projects/04-battery-multi-market/tests -q
```

Data: Energy-Charts (Fraunhofer ISE) and Open-Meteo, both CC BY 4.0.
