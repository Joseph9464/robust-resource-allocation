from dataclasses import replace
from itertools import product

import numpy as np
import pytest

from resource_allocation.algorithms.exact_solver import (
    solve_multi_period,
    solve_robust_box,
)
from resource_allocation.data_generator import GeneratorConfig, generate_instance
from resource_allocation.instance import Instance
from resource_allocation.models.robust_box import dispatch_reserved


@pytest.fixture
def instance():
    return Instance(
        capacity=np.array([[10.0, 10.0]]),
        demand=np.array([[4.0, 6.0]]),
        value=np.array([5.0]),
        penalty=np.array([3.0]),
        cost=np.array([[1.0]]),
        compatible=np.array([[True]]),
        priority=np.array([1]),
        deviation=np.array([[2.0, 2.0]]),
        failure_domain=np.array([0]),
    )


def test_hand_computed_optimum_and_dispatch_at_every_box_corner(instance):
    result = solve_robust_box(instance, switching_cost=0)
    assert result.status == "optimal"
    assert result.objective == pytest.approx(36)
    assert result.best_bound == pytest.approx(36)
    np.testing.assert_allclose(result.allocation, [[[6, 8]]])
    np.testing.assert_allclose(result.shortage, [[0, 0]])
    lower = instance.demand - instance.deviation
    upper = instance.demand + instance.deviation
    for corner in product(*zip(lower.ravel(), upper.ravel())):
        demand = np.reshape(corner, instance.demand.shape)
        dispatched, shortage = dispatch_reserved(result.allocation, demand)
        np.testing.assert_allclose(dispatched.sum(axis=0) + shortage, demand)
        assert np.all(dispatched <= result.allocation)
        np.testing.assert_allclose(shortage, 0)


def test_no_revenue_for_reserving_above_nominal_demand(instance):
    instance = replace(instance, cost=np.array([[4.0]]))
    result = solve_robust_box(instance, switching_cost=0)
    assert result.status == "optimal"
    np.testing.assert_allclose(result.allocation, [[[4, 6]]])
    np.testing.assert_allclose(result.shortage, [[2, 2]])
    assert result.objective == pytest.approx(-2)


def test_full_service_can_be_nominally_feasible_but_robustly_infeasible(instance):
    instance = replace(instance, capacity=instance.demand.copy())
    nominal = solve_multi_period(instance, switching_cost=0, require_full_service=True)
    robust = solve_robust_box(instance, switching_cost=0, require_full_service=True)
    assert nominal.status == "optimal"
    assert robust.status == "infeasible"
    assert robust.allocation is None


def test_zero_uncertainty_recovers_nominal_model():
    instance = generate_instance(GeneratorConfig(uncertainty=0))
    nominal = solve_multi_period(instance, switching_cost=1)
    robust = solve_robust_box(instance, switching_cost=1)
    assert nominal.status == robust.status == "optimal"
    assert robust.objective == pytest.approx(nominal.objective)
    np.testing.assert_allclose(robust.allocation, nominal.allocation)
    np.testing.assert_allclose(robust.shortage, nominal.shortage)


def test_generated_reservations_and_worst_case_objective():
    instance = generate_instance(GeneratorConfig())
    result = solve_robust_box(instance, switching_cost=1)
    assert result.status == "optimal"
    upper = instance.demand + instance.deviation
    allocation = result.allocation
    reserved = allocation.sum(axis=0)
    assert np.all(allocation[~instance.compatible] == 0)
    assert np.all(allocation.sum(axis=1) <= instance.capacity + 1e-7)
    np.testing.assert_allclose(reserved + result.shortage, upper)
    _, nominal_shortage = dispatch_reserved(np.maximum(allocation, 0), instance.demand)
    value = (instance.value[:, None] * (instance.demand - nominal_shortage)).sum()
    cost = (instance.cost[:, :, None] * allocation).sum()
    penalty = (instance.penalty[:, None] * result.shortage).sum()
    switching = np.abs(np.diff(allocation, axis=-1)).sum()
    assert result.objective == pytest.approx(value - cost - penalty - switching)
