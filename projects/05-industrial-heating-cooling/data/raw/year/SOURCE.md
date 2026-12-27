# Prices, CO2 intensity and weather of 2024 and 2025

`heatcool.year` downloads these files on first use. They stay out of the repository.
Downloaded on 2026-12-27.

| File | Content | Source | Licence |
|---|---|---|---|
| `price_<year>.json` | Day-ahead price DE-LU, EUR/MWh; hourly, quarter-hourly from 1 October 2025 | [Energy-Charts](https://api.energy-charts.info), `/price`, data of Bundesnetzagentur, SMARD.de | CC BY 4.0 |
| `co2_<year>.json` | CO2-equivalent intensity of Germany's electricity, g/kWh, quarter-hourly | [Energy-Charts](https://api.energy-charts.info), `/co2eq` (served, but no longer listed in the interface's description) | no licence is stated in the answer itself; Energy-Charts publishes its data under CC BY 4.0 |
| `weather_<year>.json` | Air temperature at 2 m in Darmstadt, hourly reanalysis | [Open-Meteo archive](https://open-meteo.com/en/docs/historical-weather-api) | CC BY 4.0 |

Quarter-hours are averaged to hours.
