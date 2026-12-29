"""Load every committed report CSV of the active projects into one DuckDB file.

    python scripts/build_results_db.py [--db results.duckdb]

One table per CSV, named <project>_<path under reports/>, lower case, non-alphanumerics
replaced by an underscore: projects/01-.../reports/rolling_eval_htw_H28/rolling_eval_summary.csv
becomes p01_rolling_eval_htw_h28_rolling_eval_summary. Column names are kept as written in
the CSV (some contain spaces and commas, so quote them in SQL). A CSV with an unnamed first
column (the ladder summaries) gets the column name "label".

The database is derived data and is not committed (see .gitignore). DuckDB is an optional
development dependency: pip install duckdb. docs/11-results-in-sql.md has the queries.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DB = ROOT / "results.duckdb"
PROJECT_PREFIX = {
    "01-prosumer-pv-bess-mpc-rl": "p01",
    "02-utility-hybrid-plant-dispatch": "p02",
    "03-probabilistic-forecast-to-bid": "p03",
    "04-battery-multi-market": "p04",
}


def table_name(csv: Path) -> str:
    rel = csv.relative_to(ROOT / "projects")
    project, _, *rest = rel.parts  # drop the literal "reports" directory
    stem = "_".join(rest).removesuffix(".csv")
    return PROJECT_PREFIX[project] + "_" + re.sub(r"[^a-z0-9]+", "_", stem.lower()).strip("_")


def report_csvs() -> list[Path]:
    found: list[Path] = []
    for project in PROJECT_PREFIX:
        found += sorted((ROOT / "projects" / project / "reports").rglob("*.csv"))
    return found


def build(db_path: Path = DEFAULT_DB) -> dict[str, Path]:
    """Create db_path from scratch and return {table name: source CSV}."""
    import duckdb

    if db_path.exists():
        db_path.unlink()
    tables: dict[str, Path] = {}
    con = duckdb.connect(str(db_path))
    try:
        for csv in report_csvs():
            name = table_name(csv)
            if name in tables:
                raise SystemExit(f"table name collision: {name} ({csv} and {tables[name]})")
            tables[name] = csv
            con.execute(
                f'CREATE TABLE "{name}" AS SELECT * FROM read_csv(?, header = true, sample_size = -1)',
                [csv.as_posix()],
            )
            # An unnamed first column arrives as column0 (or an empty name): call it label.
            first = con.execute(f'DESCRIBE "{name}"').fetchall()[0][0]
            if first in ("", "column0"):
                con.execute(f'ALTER TABLE "{name}" RENAME COLUMN "{first}" TO label')
    finally:
        con.close()
    return tables


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    args = ap.parse_args()
    try:
        import duckdb  # noqa: F401
    except ImportError:
        print("duckdb is not installed: pip install duckdb", file=sys.stderr)
        return 1
    tables = build(args.db)
    print(f"{len(tables)} tables written to {args.db}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
