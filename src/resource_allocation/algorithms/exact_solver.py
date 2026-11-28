"""HiGHS solver and incumbent metadata for the deterministic model."""

from dataclasses import dataclass, replace
from math import isfinite
from time import perf_counter

import numpy as np
from numpy.typing import NDArray
from pyomo import environ as pyo
from pyomo.contrib.appsi.solvers import Highs

from ..instance import Instance
from ..models.deterministic import build_single_period
from ..models.multi_period import build_multi_period
from ..models.operational import OperationalLimits, build_operational
from ..models.robust_box import build_robust_box
from ..models.robust_budgeted import build_robust_budgeted
from ..models.stochastic import DemandScenarios, build_stochastic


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
    relax_integrality: bool = False,
) -> SolveResult:
    """Solve one period with HiGHS and preserve its termination condition."""
    model = build_single_period(
        instance, period, require_full_service=require_full_service
    )
    if relax_integrality:
        pyo.TransformationFactory("core.relax_integer_vars").apply_to(model)
    result, elapsed = _run_highs(model, time_limit)
    return _extract_result(
        result,
        elapsed,
        instance.compatible.shape,
        (model,),
        single=True,
        relaxation=relax_integrality,
    )


def _run_highs(model, time_limit):
    if time_limit is not None and (not isfinite(time_limit) or time_limit <= 0):
        raise ValueError("time limit must be positive and finite")
    solver = Highs()
    solver.config.load_solution = False
    solver.config.time_limit = time_limit
    solver.highs_options.update(mip_rel_gap=0.0, mip_abs_gap=0.0)
    started = perf_counter()
    result = solver.solve(model)
    return result, perf_counter() - started


def _extract_result(
    result, elapsed, shape, blocks, *, single=False, relaxation=False
) -> SolveResult:
    objective = result.best_feasible_objective
    bound = result.best_objective_bound
    if bound is not None and not isfinite(bound):
        bound = None
    if relaxation:
        bound = objective if result.termination_condition.name == "optimal" else None
    allocation = shortage = gap = None
    if objective is not None:
        result.solution_loader.load_vars()
        allocation, shortage = _read_periods(shape, blocks)
        if single:
            allocation, shortage = allocation[:, :, 0], shortage[:, 0]
        if bound is not None and not relaxation:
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


def _read_periods(shape, blocks):
    allocation = np.zeros((*shape, len(blocks)))
    shortage = np.empty((shape[1], len(blocks)))
    for t, block in enumerate(blocks):
        for i, j in block.edges:
            allocation[i, j, t] = pyo.value(block.allocation[i, j])
        shortage[:, t] = [pyo.value(block.shortage[j]) for j in block.requests]
    return allocation, shortage


def solve_multi_period(
    instance: Instance,
    *,
    switching_cost: float,
    require_full_service: bool = False,
    time_limit: float | None = None,
    relax_integrality: bool = False,
    initial_allocation: NDArray[np.float64] | None = None,
) -> SolveResult:
    """Solve the joint horizon. Allocation axes are (resource, request, period)."""
    model = build_multi_period(
        instance,
        switching_cost=switching_cost,
        initial_allocation=initial_allocation,
        require_full_service=require_full_service,
    )
    if relax_integrality:
        pyo.TransformationFactory("core.relax_integer_vars").apply_to(model)
    result, elapsed = _run_highs(model, time_limit)
    blocks = tuple(model.period[t] for t in model.periods)
    return _extract_result(
        result, elapsed, instance.compatible.shape, blocks, relaxation=relax_integrality
    )


@dataclass(frozen=True)
class IndependentPlan:
    """Per-period solves evaluated under the joint objective."""

    period_statuses: tuple[str, ...]
    operating_value: float | None
    switching_quantity: float | None
    objective: float | None
    solve_seconds: float


def evaluate_independent_plan(
    instance: Instance,
    *,
    switching_cost: float,
    require_full_service: bool = False,
    time_limit: float | None = None,
) -> IndependentPlan:
    """Solve each period independently and charge switches afterward."""
    if not isfinite(switching_cost) or switching_cost < 0:
        raise ValueError("switching cost must be finite and nonnegative")
    results = [
        solve_single_period(
            instance,
            t,
            require_full_service=require_full_service,
            time_limit=time_limit,
        )
        for t in range(instance.demand.shape[1])
    ]
    statuses = tuple(result.status for result in results)
    elapsed = sum(result.solve_seconds for result in results)
    if any(result.allocation is None for result in results):
        return IndependentPlan(statuses, None, None, None, elapsed)

    allocation = np.stack([result.allocation for result in results], axis=-1)
    variation = float(np.abs(np.diff(allocation, axis=-1)).sum())
    operating_value = sum(result.objective for result in results)
    return IndependentPlan(
        statuses,
        operating_value,
        variation,
        operating_value - switching_cost * variation,
        elapsed,
    )


def absolute_integrality_gap(
    integer: SolveResult, relaxation: SolveResult, *, atol: float = 1e-7
) -> float | None:
    """Return LP optimum minus integer optimum for the same maximization model."""
    if (
        integer.status != "optimal"
        or relaxation.status != "optimal"
        or integer.objective is None
        or relaxation.objective is None
    ):
        return None
    difference = relaxation.objective - integer.objective
    if difference < -atol:
        raise ValueError("relaxation objective is below the integer optimum")
    return max(0.0, difference)


def solve_robust_box(
    instance: Instance,
    *,
    switching_cost: float,
    require_full_service: bool = False,
    time_limit: float | None = None,
    initial_allocation: NDArray[np.float64] | None = None,
) -> SolveResult:
    """Return reservations and worst-case shortages for the box model."""
    model = build_robust_box(
        instance,
        switching_cost=switching_cost,
        require_full_service=require_full_service,
        initial_allocation=initial_allocation,
    )
    result, elapsed = _run_highs(model, time_limit)
    blocks = tuple(model.period[t] for t in model.periods)
    return _extract_result(result, elapsed, instance.compatible.shape, blocks)


@dataclass(frozen=True, eq=False)
class BudgetedResult:
    """Nominal flow and shortage, plus the policy for realized demand."""

    solution: SolveResult
    routing: NDArray[np.float64] | None


def solve_robust_budgeted(
    instance: Instance,
    *,
    gamma: float,
    switching_cost: float,
    require_full_service: bool = False,
    time_limit: float | None = None,
) -> BudgetedResult:
    """Solve the budgeted robust routing model."""
    model = build_robust_budgeted(
        instance,
        gamma=gamma,
        switching_cost=switching_cost,
        require_full_service=require_full_service,
    )
    result, elapsed = _run_highs(model, time_limit)
    blocks = tuple(model.period[t] for t in model.periods)
    solution = _extract_result(result, elapsed, instance.compatible.shape, blocks)
    routing = None
    if solution.allocation is not None:
        routing = np.zeros_like(solution.allocation)
        for edge in model.routing_edges:
            routing[edge] = pyo.value(model.routing[edge])
    return BudgetedResult(solution, routing)


@dataclass(frozen=True, eq=False)
class StochasticResult:
    """Shared reservations in solution.allocation and scenario-specific dispatch."""

    solution: SolveResult
    dispatch: NDArray[np.float64] | None
    scenario_shortage: NDArray[np.float64] | None


def solve_stochastic(
    instance: Instance,
    scenarios: DemandScenarios,
    *,
    switching_cost: float,
    reservation_cost: float,
    require_full_service: bool = False,
    time_limit: float | None = None,
) -> StochasticResult:
    """Solve the extensive form and return each scenario's recourse."""
    model = build_stochastic(
        instance,
        scenarios,
        switching_cost=switching_cost,
        reservation_cost=reservation_cost,
        require_full_service=require_full_service,
    )
    result, elapsed = _run_highs(model, time_limit)
    reserved = model.reservation
    blocks = tuple(reserved.period[t] for t in reserved.periods)
    shape = instance.compatible.shape
    solution = _extract_result(result, elapsed, shape, blocks)
    if solution.allocation is None:
        return StochasticResult(solution, None, None)

    recourse = [
        _read_periods(
            shape, tuple(model.dispatch[s].period[t] for t in reserved.periods)
        )
        for s in model.scenarios
    ]
    dispatch, shortages = (np.stack(arrays) for arrays in zip(*recourse))
    expected_shortage = np.tensordot(scenarios.probabilities, shortages, axes=1)
    return StochasticResult(
        replace(solution, shortage=expected_shortage), dispatch, shortages
    )


def solve_operational(
    instance: Instance,
    limits: OperationalLimits,
    *,
    switching_cost: float,
    require_full_service: bool = False,
    time_limit: float | None = None,
) -> tuple[SolveResult, NDArray[np.float64] | None]:
    """Return a deterministic operational allocation and purchased capacity."""
    model = build_operational(
        instance,
        limits,
        switching_cost=switching_cost,
        require_full_service=require_full_service,
    )
    result, elapsed = _run_highs(model, time_limit)
    blocks = tuple(model.period[t] for t in model.periods)
    solution = _extract_result(result, elapsed, instance.compatible.shape, blocks)
    extra = None
    if solution.allocation is not None:
        extra = np.array(
            [
                [pyo.value(model.extra[i, t]) for t in model.periods]
                for i in model.resources
            ]
        )
    return solution, extra
