"""HiGHS solver and incumbent metadata for the deterministic model."""

from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from pyomo import environ as pyo
from pyomo.contrib.appsi.solvers import Highs

from ..instance import Instance
from ..models.deterministic import build_single_period


@dataclass(frozen=True, eq=False)
class SolveResult:
    """Incumbent and bound for the maximization problem, when available."""

    status: str
    objective: float | None
    best_bound: float | None
    mip_gap: float | None
    solve_seconds: float
    allocation: NDArray[np.float64] | None
    shortage: NDArray[np.float64] | None


def solve_single_period(
    instance: Instance,
    period: int = 0,
    *,
    require_full_service: bool = False,
    time_limit: float | None = None,
) -> SolveResult:
    """Solve one period with HiGHS and preserve its termination condition."""
    if time_limit is not None and (not isfinite(time_limit) or time_limit <= 0):
        raise ValueError("time limit must be positive and finite")
    model = build_single_period(
        instance, period, require_full_service=require_full_service
    )
    solver = Highs()
    solver.config.load_solution = False
    solver.config.time_limit = time_limit
    solver.highs_options.update(mip_rel_gap=0.0, mip_abs_gap=0.0)
    started = perf_counter()
    result = solver.solve(model)
    elapsed = perf_counter() - started

    objective = result.best_feasible_objective
    bound = result.best_objective_bound
    if bound is not None and not isfinite(bound):
        bound = None
    allocation = shortage = gap = None
    if objective is not None:
        result.solution_loader.load_vars()
        allocation = np.zeros(instance.compatible.shape)
        for edge in model.edges:
            allocation[edge] = pyo.value(model.allocation[edge])
        shortage = np.array([pyo.value(model.shortage[j]) for j in model.requests])
        if bound is not None:
            difference = max(0.0, bound - objective)
            gap = (
                difference / abs(objective)
                if objective
                else (0.0 if difference == 0 else None)
            )

    return SolveResult(
        status=result.termination_condition.name,
        objective=objective,
        best_bound=bound,
        mip_gap=gap,
        solve_seconds=elapsed,
        allocation=allocation,
        shortage=shortage,
    )
