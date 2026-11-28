"""Fit and score allocation policies on paired synthetic trajectories."""

from dataclasses import dataclass, replace
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from ..algorithms.exact_solver import (
    solve_multi_period,
    solve_robust_box,
    solve_robust_budgeted,
    solve_stochastic,
)
from ..algorithms.greedy import solve_greedy
from ..algorithms.local_search import solve_local_search
from ..algorithms.rolling_horizon import solve_rolling_horizon
from ..instance import Instance
from ..models.robust_box import dispatch_reserved
from ..models.stochastic import DemandScenarios
from .feasibility import violations
from .metrics import flow_metrics

METHODS = (
    "greedy",
    "deterministic",
    "robust_box",
    "robust_budgeted",
    "stochastic",
    "rolling_horizon",
    "local_search",
)


@dataclass(frozen=True, eq=False)
class Policy:
    kind: str
    values: NDArray[np.float64] | None
    status: str
    training_objective: float | None
    mip_gap: float | None
    fit_seconds: float


def fit_policy(
    instance: Instance,
    method: str,
    training: DemandScenarios,
    *,
    switching_cost: float,
    gamma: float,
    time_limit: float,
    max_moves: int = 5,
) -> Policy:
    """Return reservations, routing fractions, or an online-policy marker."""
    started = perf_counter()
    if method == "rolling_horizon":
        return Policy("online", None, "online", None, None, 0)
    if method == "greedy":
        flow = np.stack(
            [
                solve_greedy(instance, t).allocation
                for t in range(instance.demand.shape[1])
            ],
            axis=2,
        )
        score = flow_metrics(
            instance, instance.demand, flow, switching_cost=switching_cost
        )
        return Policy(
            "reservation",
            flow,
            "feasible",
            score["net_value"],
            None,
            perf_counter() - started,
        )
    if method == "local_search":
        result = solve_local_search(
            instance, switching_cost=switching_cost, max_moves=max_moves
        )
        return Policy(
            "reservation",
            result.allocation,
            "feasible",
            result.objective,
            None,
            perf_counter() - started,
        )

    options = {"switching_cost": switching_cost, "time_limit": time_limit}
    if method == "deterministic":
        solution = solve_multi_period(instance, **options)
    elif method == "robust_box":
        solution = solve_robust_box(instance, **options)
    elif method == "stochastic":
        solution = solve_stochastic(
            instance, training, reservation_cost=0.5, **options
        ).solution
    elif method == "robust_budgeted":
        robust = solve_robust_budgeted(instance, gamma=gamma, **options)
        solution = robust.solution
        return Policy(
            "routing",
            robust.routing,
            solution.status,
            solution.objective,
            solution.mip_gap,
            perf_counter() - started,
        )
    else:
        raise ValueError(f"unknown method: {method}")
    return Policy(
        "reservation",
        solution.allocation,
        solution.status,
        solution.objective,
        solution.mip_gap,
        perf_counter() - started,
    )


def score_policy(
    instance: Instance,
    policy: Policy,
    demand: NDArray[np.float64],
    *,
    switching_cost: float,
    horizon: int,
    time_limit: float,
) -> tuple[dict, NDArray[np.float64] | None]:
    """Apply a policy and record raw overload before common capacity clipping."""
    started = perf_counter()
    raw = None
    status = policy.status
    if policy.kind == "online":
        result = solve_rolling_horizon(
            instance,
            demand,
            horizon=horizon,
            switching_cost=switching_cost,
            time_limit=time_limit,
        )
        status = "|".join(result.period_statuses)
        flow = result.allocation if result.objective is not None else None
    elif policy.values is None:
        flow = None
    elif policy.kind == "routing":
        routing = np.maximum(policy.values, 0)
        # Remove tiny numerical overshoots of the routing simplex.
        routing = routing / np.maximum(1, routing.sum(axis=0))
        raw = routing * demand
        load = raw.sum(axis=1)
        scale = np.divide(
            instance.capacity, load, out=np.ones_like(load), where=load > 0
        )
        flow = raw * np.minimum(1, scale)[:, None, :]
    else:
        flow, _ = dispatch_reserved(np.maximum(policy.values, 0), demand)
    row = {
        "fit_status": policy.status,
        "dispatch_status": status,
        "training_objective": policy.training_objective,
        "mip_gap": policy.mip_gap,
        "fit_seconds": policy.fit_seconds,
        "dispatch_seconds": perf_counter() - started,
        "completed": flow is not None,
    }
    if flow is not None:
        realized = replace(instance, demand=demand)
        errors = violations(realized, flow, demand - flow.sum(axis=0), atol=1e-6)
        if errors:
            raise RuntimeError(f"independent feasibility check failed: {errors}")
        row.update(
            flow_metrics(
                instance, demand, flow, raw_flow=raw, switching_cost=switching_cost
            )
        )
    return row, flow
