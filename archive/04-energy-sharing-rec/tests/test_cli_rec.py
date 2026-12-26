"""Every CLI command runs end to end. This project needs no network access at all."""
from __future__ import annotations

import pytest

from rec.cli import main

SMALL = ["--days", "2", "--members", "6"]


@pytest.mark.parametrize("argv, expect", [
    (["mechanisms"], "Allocation mechanisms"),
    (["regimes"], "Legal regimes"),
    (["policy"], "Network charge on SHARED energy"),
    (["para42c", "--second-supplier", "2"], "other-supplier"),
    (["para42c", "--on", "2026-05-31"], "not met"),
    (["mechanisms", "--regime", "para_42c"], "dynamic_proportional"),
    (["game", "--regime", "para_42c"], "Core stability"),
    (["game"], "Core stability"),
    (["correlation"], "Inter-member load correlation"),
])
def test_cli_command_runs(capsys, argv, expect):
    assert main(argv + SMALL) == 0
    assert expect in capsys.readouterr().out
