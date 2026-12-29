# CLAUDE.md — AI in Renewable Energy Portfolio

This folder contains Murat's open-source **AI in Renewable Energy Portfolio**. Three active
projects live in `projects/`; three earlier ones were archived on 2026-10-09 and live in
`archive/` (see `archive/README.md`).

## 🤝 Continuity Protocol

1. Read `../AGENTS.md` (shared dual-assistant constitution: co-working mandate, tone bans, NDA boundaries).
2. Read `../HANDOFF.md` (master index).
3. Read `HANDOFF.md` in this folder for active state and recent decisions.
4. Shared skills live in `../.agents/skills/` (shared with Claude Code via `../.claude/skills` directory junction).

## 🚀 Portfolio Projects & Test Suite

The three active projects, all structured packages with full test suites:
- `projects/01-prosumer-pv-bess-mpc-rl/` (`prosumer`, 220 tests)
- `projects/02-utility-hybrid-plant-dispatch/` (`hybrid`, 327 tests)
- `projects/03-probabilistic-forecast-to-bid/` (`f2b`, 103 tests)

In progress since 2026-12-26, plan in `docs/12-plan-projects-04-05.md`:
- `projects/04-battery-multi-market/` (`bessbid`, 114 tests); imports `hybrid` and `f2b`
- `projects/05-industrial-heating-cooling/` (`heatcool`, 79 tests); work packages 1, 2, 4 and 6 of 6, started 2026-12-27

Archived, still built and still tested, but not shown in `showcase.html`:
- `archive/02-pumped-storage-rl-multimarket/` (`psw`, 27 tests)
- `archive/03-smart-ev-charging-14a/` (`evc`, 20 tests)
- `archive/04-energy-sharing-rec/` (`rec`, 41 tests)

Run everything, active and archived (957 tests, 26 of them in the root `tests/`, 2026-12-28: started without the gitignored data and with network access, 920 passed and 37 skipped with LightGBM installed; Project 01's tests download the BDEW H0 table and the thesis input year from GitHub when they are missing; CI installs the forecast extra, so it runs the LightGBM test too):
```bash
pytest -q
```

Check the showcase page after editing it:
```bash
python scripts/verify_html_integrity.py
```

Before ending a session, update this folder's `HANDOFF.md` and append a log entry.
