from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from resource_allocation.algorithms.exact_solver import (
    solve_multi_period,
    solve_robust_budgeted,
)
from resource_allocation.data_generator import GeneratorConfig, generate_instance
from resource_allocation.instance import Instance


@pytest.fixture
def instance():
    return Instance(
        capacity=np.array([[12.0]]),
        demand=np.array([[5.0], [5.0]]),
        value=np.array([4.0, 4.0]),
        penalty=np.array([1.0, 1.0]),
        cost=np.array([[0.0, 0.0]]),
        compatible=np.ones((1, 2), dtype=bool),
        priority=np.ones(2, dtype=int),
        deviation=np.array([[2.0], [2.0]]),
        failure_domain=np.array([0]),
    )


@pytest.mark.parametrize(
    ("gamma", "status"),
    [
        (0, "optimal"),
        (0.5, "optimal"),
        (1, "optimal"),
        (1.5, "infeasible"),
        (2, "infeasible"),
    ],
)
def test_full_service_threshold(instance, gamma, status):
    run = solve_robust_budgeted(
        instance, gamma=gamma, switching_cost=0, require_full_service=True
    )
    assert run.solution.status == status
    if status == "optimal":
        np.testing.assert_allclose(run.routing, 1)
    else:
        assert run.routing is None


def test_gamma_zero_matches_nominal_model():
    instance = generate_instance(GeneratorConfig())
    nominal = solve_multi_period(instance, switching_cost=1)
    run = solve_robust_budgeted(instance, gamma=0, switching_cost=1)
    assert run.solution.status == nominal.status == "optimal"
    assert run.solution.objective == pytest.approx(nominal.objective)
    np.testing.assert_allclose(run.routing * instance.demand, run.solution.allocation)


def test_maximum_budget_protects_entire_box(instance):
    run = solve_robust_budgeted(instance, gamma=2, switching_cost=0)
    assert run.solution.status == "optimal"
    np.testing.assert_allclose(run.routing.sum(), 12 / 7)
    assert run.solution.objective == pytest.approx(4 * 5 * 12 / 7 - 2)
    for shocks in product([-1, 1], repeat=2):
        realized = instance.demand + np.array(shocks)[:, None] * instance.deviation
        dispatched = run.routing * realized
        assert np.all(dispatched.sum(axis=1) <= instance.capacity + 1e-7)
        assert np.all(dispatched.sum(axis=0) <= realized + 1e-7)


def test_fractional_budget_penalty_and_no_compatible_capacity(instance):
    instance = replace(
        instance, capacity=np.array([[0.0]]), penalty=np.array([3.0, 1.0])
    )
    run = solve_robust_budgeted(instance, gamma=1.5, switching_cost=0)
    assert run.solution.status == "optimal"
    assert run.solution.objective == pytest.approx(-27)
    np.testing.assert_allclose(run.routing, 0)


def test_zero_nominal_demand_can_still_require_protection(instance):
    instance = replace(instance, demand=np.zeros((2, 1)), capacity=np.array([[1.0]]))
    nominal = solve_robust_budgeted(
        instance, gamma=0, switching_cost=0, require_full_service=True
    )
    budget = solve_robust_budgeted(
        instance, gamma=1, switching_cost=0, require_full_service=True
    )
    assert nominal.solution.status == "optimal"
    assert budget.solution.status == "infeasible"


@pytest.mark.parametrize("gamma", [-1, 3, np.nan])
def test_invalid_gamma(instance, gamma):
    with pytest.raises(ValueError, match="gamma"):
        solve_robust_budgeted(instance, gamma=gamma, switching_cost=0)
