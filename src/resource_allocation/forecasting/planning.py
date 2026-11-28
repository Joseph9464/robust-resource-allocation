"""Pre-observation allocation plans with forecast-centered demand boxes."""

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray

from ..algorithms.exact_solver import solve_robust_box
from ..evaluation.feasibility import violations
from ..evaluation.metrics import flow_metrics
from ..instance import Instance
from ..models.robust_box import dispatch_reserved


def evaluate_forecast_policy(
    instance: Instance,
    point: NDArray[np.float64],
    radii: NDArray[np.float64],
    *,
    switching_cost: float,
    time_limit: float,
) -> dict[str, float | int | bool]:
    """Apply forecasts made before each demand and score the realized decisions."""
    if point.shape != instance.demand.shape or radii.shape != (point.shape[0],):
        raise ValueError("forecast must have shape (J, T) and radii shape (J,)")
    previous = None
    flows = []
    elapsed = 0.0
    optimal_periods = 0
    for t in range(point.shape[1]):
        forecast = replace(
            instance,
            capacity=instance.capacity[:, t : t + 1],
            demand=point[:, t : t + 1],
            deviation=radii[:, None],
        )
        plan = solve_robust_box(
            forecast,
            switching_cost=switching_cost,
            initial_allocation=previous,
            time_limit=time_limit,
        )
        elapsed += plan.solve_seconds
        if plan.allocation is None:
            return {
                "completed": False,
                "optimal_periods": optimal_periods,
                "solve_seconds": elapsed,
            }
        optimal_periods += int(plan.status == "optimal")
        reserved = np.maximum(plan.allocation, 0)
        previous = reserved[:, :, 0]
        dispatched, _ = dispatch_reserved(reserved, instance.demand[:, t : t + 1])
        flows.append(dispatched)

    flow = np.concatenate(flows, axis=2)
    shortage = instance.demand - flow.sum(axis=0)
    errors = violations(instance, flow, shortage, atol=1e-6)
    if errors:
        raise RuntimeError(f"forecast-driven flow violated {errors}")
    return {
        "completed": True,
        "optimal_periods": optimal_periods,
        "solve_seconds": elapsed,
        **flow_metrics(instance, instance.demand, flow, switching_cost=switching_cost),
    }
