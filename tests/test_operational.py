from dataclasses import replace

import numpy as np
import pytest

from resource_allocation.algorithms.exact_solver import solve_operational
from resource_allocation.algorithms.local_search import solve_local_search
from resource_allocation.data_generator import GeneratorConfig, generate_instance
from resource_allocation.evaluation.feasibility import violations
from resource_allocation.instance import Instance
from resource_allocation.models.operational import OperationalLimits


@pytest.fixture
def case():
    instance = Instance(
        capacity=np.array([[0.5], [1.0], [2.0]]),
        demand=np.array([[2.0], [2.0]]),
        value=np.array([10.0, 6.0]),
        penalty=np.array([2.0, 2.0]),
        cost=np.zeros((3, 2)),
        compatible=np.array([[True, True], [True, True], [False, True]]),
        priority=np.ones(2, dtype=int),
        deviation=np.zeros((2, 1)),
        failure_domain=np.array([0, 1, 1]),
    )
    limits = OperationalLimits(
        isolation_pairs=((0, 1),),
        survival_fraction=np.array([0.5, 0.0]),
        bandwidth_per_unit=np.array([1.0, 2.0]),
        bandwidth_capacity=np.array([[1.0], [1.0], [2.0]]),
        extra_capacity=np.array([[0.5], [0.0], [0.0]]),
        extra_unit_cost=np.array([[3.0], [0.0], [0.0]]),
    )
    return instance, limits


def test_hand_computed_elastic_resilient_plan(case):
    instance, limits = case
    result, extra = solve_operational(instance, limits, switching_cost=0)
    assert result.status == "optimal"
    assert result.objective == pytest.approx(22.5)
    np.testing.assert_allclose(extra, [[0.5], [0.0], [0.0]])
    np.testing.assert_allclose(result.shortage, [[0.0], [1.0]])
    assert not violations(
        instance, result.allocation, result.shortage, limits=limits, extra=extra
    )


def test_failure_domains_not_resource_count(case):
    instance, limits = case
    same_domain = replace(instance, failure_domain=np.zeros(3, dtype=int))
    result, extra = solve_operational(same_domain, limits, switching_cost=0)
    assert result.status == "infeasible"
    assert extra is None


def test_isolation_changes_optimum(case):
    instance, limits = case
    instance = replace(
        instance, compatible=np.array([[False, False], [False, False], [True, True]])
    )
    limits = replace(
        limits,
        survival_fraction=np.zeros(2),
        bandwidth_capacity=np.full((3, 1), 10.0),
    )
    instance = replace(instance, demand=np.ones((2, 1)))
    isolated, _ = solve_operational(instance, limits, switching_cost=0)
    shared, _ = solve_operational(
        instance, replace(limits, isolation_pairs=()), switching_cost=0
    )
    assert isolated.objective == pytest.approx(8)
    assert shared.objective == pytest.approx(16)


def test_independent_audit_detects_constraint_violations(case):
    instance, limits = case
    flow = np.zeros((3, 2, 1))
    flow[0, :, 0] = 1
    flow[2, 0, 0] = 0.25
    shortage = np.zeros_like(instance.demand)
    extra = np.array([[1.0], [0.0], [0.0]])
    assert set(violations(instance, flow, shortage, limits=limits, extra=extra)) == {
        "compatibility",
        "demand_balance",
        "elasticity",
        "isolation",
        "bandwidth",
        "survival",
        "capacity",
    }


def test_local_search_improves_and_remains_feasible():
    instance = generate_instance(GeneratorConfig())
    baseline = solve_local_search(instance, switching_cost=1, max_moves=0)
    result = solve_local_search(instance, switching_cost=1, max_moves=5)
    assert baseline.objective == pytest.approx(result.initial_objective)
    assert result.objective > baseline.objective
    assert 0 < result.accepted_moves <= 5
    assert not violations(instance, result.allocation, result.shortage)
