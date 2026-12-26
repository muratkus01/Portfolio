# README rows of B3 on a day-ahead price forecast, for scripts/publish_p02.py

The rows the driver adds when its run of the publish set writes the two price-forecast tables:
one per new experiment to the README's table of commands, and one row for both tables to the
file table of reports/SOURCE.md. The format is the one the driver's docstring gives. The
tables use the two windows of the ladder tables, so no window is new. The README's section
on them is written after the run, from its tables.

    python scripts/publish_p02.py --template scripts/publish_p02_price_forecast_rows.md

## How each table is made

| [`price_forecast_2025-01-01_30d.csv`](reports/price_forecast_2025-01-01_30d.csv) | 1 to 30 January 2025 | `python -m hybrid.cli price-forecast --year 2025 --start 01-01 --days 30` |
| [`price_forecast_2025-07-01_30d.csv`](reports/price_forecast_2025-07-01_30d.csv) | 1 to 30 July 2025 | `python -m hybrid.cli price-forecast --year 2025 --start 07-01 --days 30` |

## Files

| `price_forecast_2025-01-01_30d.csv`, `price_forecast_2025-07-01_30d.csv` | {rows} | one rung, B0 to B3, with B3 planning on one rung of the day-ahead price forecast (`price_forecast`; `known_at_gate` says whether all its inputs are published by 12:00 the day before), with that forecast's errors on the window's delivery hours (`forecast_*`, `negative_hours*`), the hours it was fitted on (`training_*`) and B3's share of the headroom from B1 to B2 (`recovery`) |
