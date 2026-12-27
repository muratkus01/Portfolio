"""How long the battery plan takes to solve, by horizon and solver.

HiGHS is called as the studies call it, through scipy. CBC solves the same matrices through
PuLP, which writes a file for it; that time is part of what a user waits for and is counted.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import milp
from scipy.sparse import csr_matrix

from .battery import Battery, model

GAP = 1e-6                       # relative; proven by both solvers before they stop
WITHOUT = "HiGHS without binaries"
HIGHS, CBC = "HiGHS", "CBC"
SOLVERS = (WITHOUT, HIGHS, CBC)


def _cbc(problem: dict, time_limit: float) -> float | None:
    import pulp

    c, bounds = problem["c"], problem["bounds"]
    lp = pulp.LpProblem("battery", pulp.LpMinimize)
    low = np.broadcast_to(bounds.lb, c.shape)
    x = [pulp.LpVariable(f"x{i}", low[i], bounds.ub[i],
                         pulp.LpInteger if whole else pulp.LpContinuous)
         for i, whole in enumerate(problem["integrality"])]
    lp += pulp.LpAffineExpression(zip(x, c))
    for rule in problem["constraints"]:
        a = csr_matrix(rule.A)
        a.eliminate_zeros()
        least, most = (np.broadcast_to(b, a.shape[0]) for b in (rule.lb, rule.ub))
        for i in range(a.shape[0]):
            at = slice(a.indptr[i], a.indptr[i + 1])
            row = pulp.LpAffineExpression((x[j], v) for j, v in zip(a.indices[at], a.data[at]))
            if least[i] == most[i]:
                lp += row == most[i]
            else:
                lp += row <= most[i]
    # No `threads`: CBC is single-threaded without it. With threads=1 it starts a worker thread
    # and hung in 17 of 2,500 runs of one problem, where its time limit does not help either.
    lp.solve(pulp.PULP_CBC_CMD(msg=False, gapRel=GAP, timeLimit=time_limit))
    done = lp.status == pulp.LpStatusOptimal and lp.sol_status == pulp.LpSolutionOptimal
    return float(pulp.value(lp.objective)) if done else None


def solve(price: np.ndarray, bat: Battery, dt: float, solver: str,
          time_limit: float = 60.0) -> tuple[float | None, float]:
    """Net revenue in EUR of the best schedule and the seconds it took to find and prove it.

    The revenue is None if the solver had not proven it within the time limit. Without
    binaries it is an upper bound (`battery.plan`).
    """
    if solver not in SOLVERS:
        raise ValueError(f"unknown solver {solver!r}, one of {SOLVERS}")
    begin = time.perf_counter()
    problem = model(price, bat, solver != WITHOUT, dt)
    if solver == CBC:
        cost = _cbc(problem, time_limit)
    else:
        res = milp(**problem, options={"mip_rel_gap": GAP, "time_limit": time_limit})
        cost = float(res.fun) if res.status == 0 else None
    return None if cost is None else -cost, time.perf_counter() - begin
