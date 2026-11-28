"""Feasible quantity moves for the nominal joint plan."""

from dataclasses import dataclass
from math import isfinite
from time import perf_counter

import numpy as np
from numpy.typing import NDArray

from ..evaluation.feasibility import violations
from ..instance import Instance
from .greedy import solve_greedy


@dataclass(frozen=True, eq=False)
class LocalSearchResult:
    objective: float
    initial_objective: float
    accepted_moves: int
    allocation: NDArray[np.float64]
    shortage: NDArray[np.float64]
    solve_seconds: float


def _moves(instance: Instance, plane: NDArray[np.float64], period: int):
    spare = instance.capacity[:, period] - plane.sum(axis=1)
    unmet = instance.demand[:, period] - plane.sum(axis=0)
    for i, j in zip(*np.nonzero(instance.compatible), strict=True):
        yield None, (i, j), min(spare[i], unmet[j])
        if plane[i, j] <= 0:
            continue
        yield (i, j), None, plane[i, j]
        for k in np.flatnonzero(instance.compatible[i]):
            if k != j:
                yield (i, j), (i, k), min(plane[i, j], unmet[k])
        for k in np.flatnonzero(instance.compatible[:, j]):
            if k != i:
                yield (i, j), (k, j), min(plane[i, j], spare[k])


def solve_local_search(
    instance: Instance, *, switching_cost: float, max_moves: int = 5
) -> LocalSearchResult:
    """Improve a greedy plan with add, remove, swap and reassignment moves."""
    if not isfinite(switching_cost) or switching_cost < 0:
        raise ValueError("switching cost must be finite and nonnegative")
    if type(max_moves) is not int or max_moves < 0:
        raise ValueError("max_moves must be a nonnegative integer")
    started = perf_counter()
    periods = instance.demand.shape[1]
    flow = np.stack(
        [solve_greedy(instance, t).allocation for t in range(periods)], axis=2
    )
    gains = instance.value + instance.penalty - instance.cost

    def score(plan):
        return float(
            (gains[:, :, None] * plan).sum()
            - (instance.penalty[:, None] * instance.demand).sum()
            - switching_cost * np.abs(np.diff(plan, axis=2)).sum()
        )

    objective = initial = score(flow)
    accepted = 0
    for _ in range(max_moves):
        best = None
        best_score = objective
        for t in range(periods):
            for source, target, quantity in _moves(instance, flow[:, :, t], t):
                if quantity <= 1e-9:
                    continue
                candidate = flow.copy()
                if source is not None:
                    candidate[*source, t] -= quantity
                if target is not None:
                    candidate[*target, t] += quantity
                candidate_score = score(candidate)
                if candidate_score <= best_score + 1e-9:
                    continue
                shortage = instance.demand - candidate.sum(axis=0)
                if not violations(instance, candidate, shortage):
                    best = candidate
                    best_score = candidate_score
        if best is None:
            break
        flow = best
        objective = best_score
        accepted += 1

    return LocalSearchResult(
        objective,
        initial,
        accepted,
        flow,
        instance.demand - flow.sum(axis=0),
        perf_counter() - started,
    )
