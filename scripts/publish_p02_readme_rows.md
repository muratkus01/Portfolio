# README rows of B3's seed tables, for scripts/publish_p02.py

The rows the driver adds when its run of the publish set writes the tables of B3 on seeds 1
and 2: one per new experiment to the README's table of commands, and one row for the four
tables to the file table of reports/SOURCE.md. The format is the one the driver's docstring
gives. The seed tables use the two windows of the ladder tables, so no window is new. The
README's table of B3 over three seeds is written after the run, from its tables.

## How each table is made

| [`ladder_2025-01-01_30d_seed-1.csv`](reports/ladder_2025-01-01_30d_seed-1.csv) | 1 to 30 January 2025 | `python -m hybrid.cli ladder --year 2025 --start 01-01 --days 30 --seed 1` |
| [`ladder_2025-01-01_30d_seed-2.csv`](reports/ladder_2025-01-01_30d_seed-2.csv) | 1 to 30 January 2025 | `python -m hybrid.cli ladder --year 2025 --start 01-01 --days 30 --seed 2` |
| [`ladder_2025-07-01_30d_seed-1.csv`](reports/ladder_2025-07-01_30d_seed-1.csv) | 1 to 30 July 2025 | `python -m hybrid.cli ladder --year 2025 --start 07-01 --days 30 --seed 1` |
| [`ladder_2025-07-01_30d_seed-2.csv`](reports/ladder_2025-07-01_30d_seed-2.csv) | 1 to 30 July 2025 | `python -m hybrid.cli ladder --year 2025 --start 07-01 --days 30 --seed 2` |

## Files

| `ladder_2025-01-01_30d_seed-1.csv`, `ladder_2025-01-01_30d_seed-2.csv`, `ladder_2025-07-01_30d_seed-1.csv`, `ladder_2025-07-01_30d_seed-2.csv` | {rows} | the same as the two ladder tables, with B3's forecast errors drawn from seed 1 or 2 instead of 0 |
