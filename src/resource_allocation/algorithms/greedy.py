"""Solver-free greedy allocation for a nominal period with allowed shortages."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from ..instance import Instance


@dataclass(frozen=True, eq=False)
class GreedyResult:
    """Feasible allocation and independently computable objective."""

    objective: float
    allocation: NDArray[np.float64]
    shortage: NDArray[np.float64]
    solve_seconds: float


def solve_greedy(instance: Instance, period: int = 0) -> GreedyResult:
    """Fill profitable compatible edges in descending priority and marginal value."""
    if not 0 <= period < instance.demand.shape[1]:
        raise ValueError("period is outside the instance horizon")
    started = perf_counter()
    residual = instance.capacity[:, period].astype(float, copy=True)
    shortage = instance.demand[:, period].astype(float, copy=True)
    allocation = np.zeros(instance.compatible.shape)
    marginal = instance.value + instance.penalty - instance.cost
    edges = zip(*np.nonzero(instance.compatible & (marginal > 0)))
    for i, j in sorted(
        edges,
        key=lambda edge: (-int(instance.priority[edge[1]]), -marginal[edge], *edge),
    ):
        quantity = min(residual[i], shortage[j])
        allocation[i, j] = quantity
        residual[i] -= quantity
        shortage[j] -= quantity

    objective = (
        instance.value @ allocation.sum(axis=0)
        - (instance.cost * allocation).sum()
        - instance.penalty @ shortage
    )
    return GreedyResult(
        float(objective), allocation, shortage, perf_counter() - started
    )
