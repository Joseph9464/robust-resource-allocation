"""Causal receding-horizon optimization with persistence forecasts."""

from dataclasses import dataclass, replace
from math import isfinite

import numpy as np
from numpy.typing import NDArray

from ..instance import Instance
from .exact_solver import solve_multi_period


@dataclass(frozen=True, eq=False)
class RollingResult:
    """Implemented decisions and termination statuses up to the last attempted period."""

    period_statuses: tuple[str, ...]
    objective: float | None
    allocation: NDArray[np.float64]
    shortage: NDArray[np.float64]
    solve_seconds: float


def solve_rolling_horizon(
    instance: Instance,
    observed_demand: NDArray[np.float64],
    *,
    horizon: int,
    switching_cost: float,
    require_full_service: bool = False,
    time_limit: float | None = None,
) -> RollingResult:
    """Simulate observing one period at a time with forecastable capacity."""
    if type(horizon) is not int or horizon < 1:
        raise ValueError("horizon must be a positive integer")
    if not isfinite(switching_cost) or switching_cost < 0:
        raise ValueError("switching cost must be finite and nonnegative")
    if observed_demand.shape != instance.demand.shape:
        raise ValueError("observed demand must have shape (J, T)")

    allocations = []
    shortages = []
    statuses = []
    elapsed = 0.0
    previous = None
    periods = instance.demand.shape[1]
    for t in range(periods):
        end = min(t + horizon, periods)
        demand = np.repeat(observed_demand[:, t : t + 1], end - t, axis=1)
        forecast = replace(
            instance,
            capacity=instance.capacity[:, t:end],
            demand=demand,
            deviation=np.zeros_like(demand),
        )
        result = solve_multi_period(
            forecast,
            switching_cost=switching_cost,
            initial_allocation=previous,
            require_full_service=require_full_service,
            time_limit=time_limit,
        )
        statuses.append(result.status)
        elapsed += result.solve_seconds
        if result.allocation is None:
            break
        previous = result.allocation[:, :, 0].copy()
        allocations.append(previous)
        shortages.append(result.shortage[:, 0].copy())

    flow = (
        np.stack(allocations, axis=2)
        if allocations
        else np.empty((*instance.compatible.shape, 0))
    )
    shortage = (
        np.stack(shortages, axis=1)
        if shortages
        else np.empty((instance.demand.shape[0], 0))
    )
    objective = None
    if len(allocations) == periods:
        value = (instance.value[:, None] * flow.sum(axis=0)).sum()
        cost = (instance.cost[:, :, None] * flow).sum()
        penalty = (instance.penalty[:, None] * shortage).sum()
        switching = switching_cost * np.abs(np.diff(flow, axis=2)).sum()
        objective = float(value - cost - penalty - switching)
    return RollingResult(tuple(statuses), objective, flow, shortage, elapsed)
