"""The committed results: each table the README quotes, as a CSV in reports/, with what it
was computed from.

    python -m hybrid.cli report                        the publish set, one after another
    python -m hybrid.cli report --only sizing_2024     a part of it; processes running other
                                                       parts can work side by side
    python -m hybrid.cli report --commands FILE        the set of command lines FILE holds

Each experiment is a command of `hybrid.cli` from the pinned PUBLISH_SET, run with --out
reports/<name>.csv, where the name is the command, the window and every option that is off
its default (`experiments`). Two files beside the tables gather what they rest on:

    window_stats.csv  per window: prices, generation and whether the connection binds
    run_meta.csv      per experiment: command, commit, environment, input data, wall time,
                      and for aFRR the results file read and the rules checked against

Each experiment replaces its own rows there under a lock, so parts run apart add up to one
file, and rerunning an experiment updates its rows only.
"""
from __future__ import annotations

import shlex
import time
from datetime import datetime, timezone
from pathlib import Path

from . import afrr_data, cli, data, synthetic, tables
from .config import RunConfig
from .market import market_values
from .provenance import environment, frame_sha256, git_state

# The project folder, found from this file rather than the working directory, so that the
# tables land in the project's reports/ wherever the report is started.
PROJECT_DIR = Path(__file__).resolve().parents[2]
REPORTS_DIR = PROJECT_DIR / "reports"

# The experiments behind the README, as hybrid.cli command lines: B0 to B2 and "B2 no battery"
# over five connections, the negative-price rule by vintage, and the battery's value split
# into arbitrage and the connection limit's effect, each over the calendar years 2024 and
# 2025; B3 at the default plant on 30-day windows from 1 January and 1 July 2025; and the B3
# ablation on the showcase's synthetic inputs.
# decompose runs at the default 60 MW and at 30 MW. On national factors the plant's
# generation never reaches 60 MW in either year, so there the connection limit's effect is 0:
# by construction where peak generation plus the battery's 20 MW stays below 60 MW, as in
# 2025, and because B2 never needs the headroom in 2024. 30 MW is the widest connection of
# the sizing sweep that the generation exceeds in both, as the B0 rows' forced curtailment
# shows.
# afrr runs the ladder without aFRR capacity and with it at 20, 30 and 60 MW: B2 over the
# full years with the default 4-hour positive band, with a 1-hour band, and in 2025 paid the
# German average or marginal price instead of its bids; and B3 on the 2025 windows, whose
# first ten days chose its rules, and on the 2024 windows, which played no part in that.
# ladder runs once more on each 2025 window with B3's forecast errors drawn from seeds 1 and
# 2, so that the README can give the spread of B3's recovery over three draws, not one.
# price-forecast runs B3 on the same two windows on a day-ahead price forecast issued at 12:00
# the day before, rung by rung, in place of the synthetic price forecast and the true-price mask.
PUBLISH_SET = (
    "sizing --year 2024 --full-year",
    "sizing --year 2025 --full-year",
    "negprice --year 2024 --full-year",
    "negprice --year 2025 --full-year",
    "decompose --year 2024 --full-year",
    "decompose --year 2025 --full-year",
    "decompose --year 2024 --full-year --conn 30",
    "decompose --year 2025 --full-year --conn 30",
    "ladder --year 2025 --start 01-01 --days 30",
    "ladder --year 2025 --start 07-01 --days 30",
    "b3-ablation --synthetic-demo",
    "afrr --year 2024 --full-year --fast",
    "afrr --year 2025 --full-year --fast",
    "afrr --year 2024 --full-year --fast --up-hours 1",
    "afrr --year 2025 --full-year --fast --up-hours 1",
    "afrr --year 2025 --full-year --fast --basis average",
    "afrr --year 2025 --full-year --fast --basis marginal",
    "afrr --year 2025 --start 01-01 --days 30",
    "afrr --year 2025 --start 07-01 --days 30",
    "afrr --year 2024 --start 01-01 --days 30",
    "afrr --year 2024 --start 07-01 --days 30",
    "ladder --year 2025 --start 01-01 --days 30 --seed 1",
    "ladder --year 2025 --start 01-01 --days 30 --seed 2",
    "ladder --year 2025 --start 07-01 --days 30 --seed 1",
    "ladder --year 2025 --start 07-01 --days 30 --seed 2",
    "price-forecast --year 2025 --start 01-01 --days 30",
    "price-forecast --year 2025 --start 07-01 --days 30",
)


def experiments(commands: tuple[str, ...] | None = None) -> dict[str, str]:
    """Name each command line after its command, its window and every other option that is
    not at its default, e.g. "ladder_2025-07-01_30d" or "ladder_2025-01-01_30d_horizon-48".

    commands: hybrid.cli command lines, PUBLISH_SET by default.
    Returns {experiment name: command line}, in the given order.
    Raises ValueError where two command lines are one experiment, as both would write its
    table, and for a line that runs no experiment.
    """
    parser = cli.build_parser()
    named = {}
    for command in PUBLISH_SET if commands is None else commands:
        args = parser.parse_args(shlex.split(command))
        if args.cmd == "report":
            raise ValueError(f"{command!r} is not an experiment")
        name = _name(args, vars(parser.parse_args([args.cmd])))
        if name in named:
            raise ValueError(f"{named[name]!r} and {command!r} are one experiment, {name}")
        named[name] = command
    return named


# Options that do not set an experiment apart: the window is in its name already, and the
# others change only what is printed or where the result is written.
_UNNAMED = {"cmd", "func", "year", "days", "start", "synthetic_demo", "progress", "out"}


def _name(args, defaults: dict) -> str:
    """An experiment's name: command and window, then each option that is off its default.

    args: a parsed command line. defaults: the same command's parsed defaults, as a dict.
    Returns e.g. "ladder_2025-01-01_30d_neg-rule-six_hour_fast".
    """
    name = f"{args.cmd.replace('-', '_')}_{cli.window_label(args)}"
    for key, value in vars(args).items():
        if key in _UNNAMED or value == defaults[key]:
            continue
        option = key.replace("_", "-")
        if value is True:
            name += f"_{option}"
        else:
            name += f"_{option}-{value:g}" if isinstance(value, float) else f"_{option}-{value}"
    return name


def read_commands(path: Path) -> tuple[str, ...]:
    """The command lines a set file holds, for `experiments`: one hybrid.cli command line per
    line, e.g. "ladder --year 2025 --days 30 --horizon 48"; blank lines and text from '#' on
    are left out.

    path: the file. Returns its command lines, in the file's order.
    """
    lines = (line.split("#", 1)[0].strip()
             for line in path.read_text(encoding="utf-8").splitlines())
    return tuple(line for line in lines if line)


def cmd_report(args) -> None:
    """Run the publish set, or the set a file holds, or the experiments of it --only names,
    into the reports folder.

    args: parsed arguments of `hybrid.cli report`: commands (a file of command lines, or None
    for PUBLISH_SET), only (names or None), reports_dir (a path, or None for REPORTS_DIR) and
    argv, the command line it was started with.
    Raises ValueError naming any experiment --only asks for that the set does not hold.
    """
    reports = Path(args.reports_dir) if args.reports_dir else REPORTS_DIR
    plan = experiments(None if args.commands is None else read_commands(Path(args.commands)))
    unknown = sorted(set(args.only or ()) - set(plan))
    if unknown:
        raise ValueError(f"no experiment {unknown} in the set: {list(plan)}")
    # read before anything is written, and outside the reports folder, so that the tables
    # this run writes do not count as changes to the code that wrote them
    code = git_state(PROJECT_DIR, reports)
    env = environment()
    for name, command in plan.items():
        if not args.only or name in args.only:
            run_experiment(name, command, reports, args.argv, code, env)


def run_experiment(name: str, command: str, reports: Path, argv: list[str], code: dict,
                   env: dict) -> None:
    """Run one experiment into reports/<name>.csv, then put its rows into window_stats.csv and
    run_meta.csv.

    name, command: the experiment and its hybrid.cli command line, as `experiments` gives.
    reports: the folder to write. argv: the report's own command line.
    code, env: `git_state(...)` and `environment()`, read once per report.
    """
    args = cli.build_parser().parse_args([*shlex.split(command),
                                          "--out", str(reports / f"{name}.csv")])
    args.inputs = {}              # the commands note each frame they load here
    print(f"\n=== {name}: python -m hybrid.cli {command}", flush=True)
    started = datetime.now(timezone.utc)
    t0 = time.perf_counter()
    args.func(args)
    run = {"command": command, "argv": shlex.join(argv),
           "started_utc": started.isoformat(timespec="seconds"),
           "wall_time_s": round(time.perf_counter() - t0, 1)}
    meta = [{"experiment": name, "section": section, "item": item, "value": value}
            for section, item, value in _meta(run, code, env, args.inputs,
                                              getattr(args, "afrr_sources", {}))]
    tables.merge_csv(reports / "run_meta.csv", meta, "experiment")
    tables.merge_csv(reports / "window_stats.csv", [_window_stats(args)], "window")


def _meta(run: dict, code: dict, env: dict, inputs: dict,
          afrr_sources: dict | None = None) -> list[tuple]:
    """run_meta's rows for one experiment, as (section, item, value).

    run, code, env: what ran, from which commit, with which versions.
    inputs: the frames the experiment loaded, {label: {"year", "days", "frame"}}.
    afrr_sources: the aFRR results files it read, {year: (url, sha256)}, as the afrr command
        records them in args.afrr_sources; none for any other experiment.
    Returns the rows: run, code and environment; the SHA-256 of each input frame; the
    Energy-Charts requests behind each year loaded; where it read aFRR results, each file's
    URL and SHA-256 and the rule documents of its year (`afrr_data.rule_documents`); the
    installed capacity the factors were divided by, per month; and the market-value proxy of
    each month and year loaded whole.
    """
    rows = [("run", key, value) for key, value in run.items()]
    rows += [("code", key, value) for key, value in code.items()]
    rows += [("environment", key, value) for key, value in env.items()]
    rows += [("input_sha256", label, frame_sha256(rec["frame"])) for label, rec in inputs.items()]
    years = sorted({rec["year"] for rec in inputs.values() if rec["year"] is not None})
    rows += [("source_url", f"{year} {dataset}", url) for year in years
             for dataset, url in data.source_urls(year).items()]
    rows += _afrr_meta(afrr_sources or {})
    months = {}
    for rec in inputs.values():
        if rec["year"] is not None:
            months.update(data.monthly_capacity(rec["frame"].index).to_dict("index"))
    rows += [("capacity_mw", f"{month} {name}", float(cap[column]))
             for month, cap in sorted(months.items())
             for name, column in (("wind_onshore", "wind_mw"), ("solar_dc", "pv_mw"))]
    for rec in inputs.values():
        if rec["year"] is not None and rec["days"] is None:
            weights = data.market_value_weights(rec["frame"])
            for period in ("month", "year"):
                values = market_values(rec["frame"]["price_eur_mwh"], weights, period)
                rows += [("market_value_proxy_eur_mwh", f"{key} {tech}", float(row[tech]))
                         for key, row in values.iterrows() for tech in ("wind", "pv")]
    return rows


def _afrr_meta(afrr_sources: dict) -> list[tuple]:
    """run_meta's aFRR rows, none for an experiment that read no aFRR results file: per file
    ("afrr_source", "<year> url" and "<year> sha256", ...), then the rule documents its years
    were checked against, ("afrr_rules", document and version, date), each once.

    afrr_sources: {year: (url, sha256)}, e.g. {2025: ("https://www.regelleistung.net/...",
        "12e81c23...")}.
    """
    rows = []
    for year, (url, sha256) in sorted(afrr_sources.items()):
        rows += [("afrr_source", f"{year} url", url), ("afrr_source", f"{year} sha256", sha256)]
    documents = dict.fromkeys(document for year in sorted(afrr_sources)
                              for document in afrr_data.rule_documents(year))
    return rows + [("afrr_rules", name, date) for name, date in documents]


def _window_stats(args) -> dict:
    """window_stats.csv's row for an experiment's window: for the default plant on
    Energy-Charts data, for the demo's own plant on the showcase's synthetic inputs."""
    label = cli.window_label(args)
    if getattr(args, "synthetic_demo", False):
        demo = synthetic.demo_inputs()
        window = tables.window_columns("synthetic (showcase demo_05)", None, len(demo.price),
                                       demo.run.dt)
        return tables.window_stats(label, demo.wind, demo.pv, demo.price, demo.run, window)
    run = RunConfig()
    frame = cli.load_window(args, run.dt)
    wind, pv, price = data.to_plant(frame, run.plant.wind_mw, run.plant.pv_mw)
    window = tables.window_columns("Energy-Charts", args.year, len(frame), run.dt, frame.index)
    return tables.window_stats(label, wind, pv, price, run, window)
