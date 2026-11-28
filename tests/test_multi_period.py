from dataclasses import replace

import numpy as np
import pytest

from resource_allocation.algorithms.exact_solver import (
    evaluate_independent_plan,
    solve_multi_period,
    solve_single_period,
)
from resource_allocation.instance import Instance


@pytest.fixture
def instance():
    return Instance(
        capacity=np.array([[1.0, 0.0], [1.0, 1.0]]),
        demand=np.ones((1, 2)),
        value=np.array([10.0]),
        penalty=np.array([0.0]),
        cost=np.array([[0.0], [2.0]]),
        compatible=np.ones((2, 1), dtype=bool),
        priority=np.array([1]),
        deviation=np.zeros((1, 2)),
        failure_domain=np.array([0, 1]),
    )


def test_joint_plan_avoids_expensive_switch(instance):
    result = solve_multi_period(instance, switching_cost=3)
    independent = evaluate_independent_plan(instance, switching_cost=3)
    assert result.status == "optimal"
    assert result.objective == pytest.approx(16)
    np.testing.assert_allclose(result.allocation, [[[0, 0]], [[1, 1]]])
    assert independent.period_statuses == ("optimal", "optimal")
    assert independent.operating_value == pytest.approx(18)
    assert independent.switching_quantity == pytest.approx(2)
    assert independent.objective == pytest.approx(12)


@pytest.mark.parametrize("rate", [0, 1])
def test_objective_and_demand_balance(instance, rate):
    result = solve_multi_period(instance, switching_cost=rate)
    flow = result.allocation
    assert result.status == "optimal"
    np.testing.assert_allclose(flow.sum(axis=0) + result.shortage, instance.demand)
    assert np.all(flow.sum(axis=1) <= instance.capacity + 1e-7)
    operating = (instance.value[:, None] * flow.sum(axis=0)).sum()
    operating -= (instance.cost[:, :, None] * flow).sum()
    expected = operating - rate * np.abs(np.diff(flow, axis=-1)).sum()
    assert result.objective == pytest.approx(expected)
    if rate == 0:
        assert result.objective == pytest.approx(18)


def test_one_period_matches_single_solver(instance):
    instance = replace(
        instance,
        capacity=instance.capacity[:, :1],
        demand=instance.demand[:, :1],
        deviation=instance.deviation[:, :1],
    )
    single = solve_single_period(instance)
    joint = solve_multi_period(instance, switching_cost=3)
    assert joint.status == single.status == "optimal"
    assert joint.objective == pytest.approx(single.objective)
    np.testing.assert_allclose(joint.allocation[..., 0], single.allocation)
    np.testing.assert_allclose(joint.shortage[..., 0], single.shortage)


def test_full_service_infeasibility(instance):
    instance = replace(instance, demand=2 * instance.demand)
    result = solve_multi_period(instance, switching_cost=1, require_full_service=True)
    independent = evaluate_independent_plan(
        instance, switching_cost=1, require_full_service=True
    )
    assert result.status == "infeasible"
    assert result.allocation is None
    assert independent.period_statuses == ("optimal", "infeasible")
    assert independent.objective is None


def test_reject_negative_switching_cost(instance):
    with pytest.raises(ValueError, match="nonnegative"):
        solve_multi_period(instance, switching_cost=-1)
