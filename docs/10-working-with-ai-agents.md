# Working with an AI coding agent

This repository was written with Claude Code, Anthropic's coding agent, working in the
repository under my direction. This page says what the agent does here, what is checked
before a result is trusted, and three errors that the checks found. Every claim names the
file or commit that shows it.

## What the agent does

- **Writes code and tests from a plan.** The repository's `CLAUDE.md` tells a session where
  the projects are and how to run the suite; `HANDOFF.md` records the state of the work and a
  dated log line for each session, so a new session starts from the record, not from memory.
- **Runs the suite and reads the output.** A session reports a test result only after
  running it (`pytest -q` from the repository root, the same command CI runs in
  `.github/workflows/tests.yml`).
- **Reviews earlier work.** A session reads what earlier sessions committed and checks it
  against the code. Project 03's README records one such pass: the regression tests for two
  of its fixes "came later, after a review found them missing" (section 3).

## What is checked before a result counts

- **Every README number is read from a committed CSV by a test.** Project 02 since
  `95ec618`, Project 01 since `0981245`, Project 03 since `535b7ec`, and the front page in
  `tests/test_front_page.py`. A changed figure, or a figure with no table behind it, fails CI.
- **The test does fail when a number is wrong.** Project 01's and Project 03's README tests
  were checked by changing quoted numbers one at a time and seeing the suite fail, as the
  commit messages of `0981245` and `535b7ec` record.
- **Forecasts see only what was known when the decision was made.** Information-set tests
  corrupt every input outside that set and require identical features
  (`projects/03-probabilistic-forecast-to-bid/tests/test_learned.py`,
  `projects/01-prosumer-pv-bess-mpc-rl/tests/test_learned_load.py`), and Project 01's
  controller is tested never to plan past the last published price
  (`projects/01-prosumer-pv-bess-mpc-rl/tests/test_rolling_realistic.py`).
- **A test window is evaluated once.** Project 03's `backtest --phase test` refuses to
  overwrite `reports/test/`.
- **What stays with me:** the choice of method and data, what a result means, and every
  statement about German market rules. A passing run reported by the agent is not evidence
  until the output or the CSV has been read.

## Three errors the checks found

**1. A silent default turned a scenario grid into zeros** (`0585dab`). The overnight
scenario runner read Project 03's results with `dict.get(key, 0.0)` under key names the
settlement function did not return, so every metric of every scenario was 0.0. The lookups are now strict, and
`scripts/run_overnight_simulations.py` raises if any metric column of a project is 0.0 in
every scenario.

**2. A headline figure could not be reproduced** (`ac498d6`). Project 03's earlier README
reported that its controller beat the rule by 286,110 EUR in 30 days. Rebuilding the
pipeline showed that the figure came from a model in which intraday trading could not earn
anything, with a synthetic imbalance price and forecasts issued after the gate closure.
The figure was withdrawn; section 3 of
[Project 03's README](../projects/03-probabilistic-forecast-to-bid/README.md#3-errors-found-and-fixed-in-this-rebuild)
lists the ten errors and which of them now have a regression test.

**3. README figures with nothing behind them** (`95ec618`, `0981245`). Project 01's and
Project 02's README numbers had been worked out in console runs and scripts that no
committed file kept, so nothing tied them to the code that made them. The README tests are
the answer: the tables are compared cell by cell and each quoted number in its own
sentence, and `scripts/publish_p02.py` reruns every Project 02 table at one commit.

## What this does not replace

The agent writes most of the code fast; it does not decide whether a model is the right
one, and it can be confidently wrong about a regulation or about what a dataset contains.
The checks above catch what can be tested. The rest is read and decided by me.
