"""Compare stochastic and box reservations on a common held-out sample."""

import json

import numpy as np

from resource_allocation.algorithms.exact_solver import (
    solve_robust_box,
    solve_stochastic,
)
from resource_allocation.data_generator import GeneratorConfig, generate_instance
from resource_allocation.instance import Instance
from resource_allocation.models.stochastic import DemandScenarios, sample_scenarios


def evaluate(
    instance: Instance,
    reservations: np.ndarray,
    scenarios: DemandScenarios,
    *,
    reservation_cost: float,
    switching_cost: float,
) -> dict[str, float]:
    """Apply the same cost-aware dispatch and score to either fixed plan."""
    residual = scenarios.demand.copy()
    dispatch_value = np.zeros(len(scenarios.probabilities))
    for j in range(instance.demand.shape[0]):
        for i in np.argsort(instance.cost[:, j], kind="stable"):
            margin = instance.value[j] + instance.penalty[j] - instance.cost[i, j]
            if margin <= 0:
                break
            served = np.minimum(residual[:, j, :], reservations[i, j, :])
            residual[:, j, :] -= served
            dispatch_value += (instance.value[j] - instance.cost[i, j]) * served.sum(
                axis=1
            )

    shortage = residual.sum(axis=(1, 2))
    penalty = (residual * instance.penalty[:, None]).sum(axis=(1, 2))
    fixed_cost = reservation_cost * reservations.sum()
    fixed_cost += switching_cost * np.abs(np.diff(reservations, axis=-1)).sum()
    scores = dispatch_value - penalty - fixed_cost
    return {
        "expected_score": float(scenarios.probabilities @ scores),
        "worst_sampled_score": float(scores.min()),
        "expected_shortage": float(scenarios.probabilities @ shortage),
    }


def main() -> None:
    instance = generate_instance(GeneratorConfig())
    training = sample_scenarios(instance, count=5, seed=123)
    held_out = sample_scenarios(instance, count=100, seed=456)
    options = {"reservation_cost": 0.5, "switching_cost": 1.0}
    stochastic = solve_stochastic(instance, training, **options).solution
    box = solve_robust_box(instance, switching_cost=options["switching_cost"])
    results = {}
    for name, solution in (("stochastic", stochastic), ("box", box)):
        if solution.status != "optimal" or solution.allocation is None:
            raise RuntimeError(f"{name} solve terminated with {solution.status}")
        results[name] = evaluate(
            instance, np.maximum(solution.allocation, 0), held_out, **options
        )
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
