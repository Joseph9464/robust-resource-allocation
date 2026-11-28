from dataclasses import replace

import numpy as np
import pytest

from resource_allocation.algorithms.exact_solver import solve_single_period
from resource_allocation.data_generator import GeneratorConfig, generate_instance
from resource_allocation.instance import Instance


@pytest.fixture
def hand_instance():
    return Instance(
        capacity=np.array([[2.0], [4.0]]),
        demand=np.array([[5.0]]),
        value=np.array([4.0]),
        penalty=np.array([2.0]),
        cost=np.array([[1.0], [3.0]]),
        compatible=np.ones((2, 1), dtype=bool),
        priority=np.array([1]),
        deviation=np.array([[0.0]]),
        failure_domain=np.array([0, 1]),
    )


def test_hand_computed_optimum(hand_instance):
    result = solve_single_period(hand_instance)
    assert result.status == "optimal"
    assert result.objective == pytest.approx(9)
    assert result.best_bound == pytest.approx(9)
    assert result.mip_gap == pytest.approx(0)
    np.testing.assert_allclose(result.allocation, [[2], [3]])
    np.testing.assert_allclose(result.shortage, [0])


@pytest.mark.parametrize("blocked", [False, True])
def test_shortage_and_infeasibility(hand_instance, blocked):
    compatible = np.array([[not blocked], [False]])
    instance = replace(hand_instance, compatible=compatible)
    partial = solve_single_period(instance)
    assert partial.status == "optimal"
    assert partial.shortage == pytest.approx([5 if blocked else 3])
    assert partial.objective == pytest.approx(-10 if blocked else 0)

    mandatory = solve_single_period(instance, require_full_service=True)
    assert mandatory.status == "infeasible"
    assert mandatory.objective is None
    assert mandatory.allocation is None
    assert mandatory.shortage is None


def test_generated_allocation_and_economics():
    instance = generate_instance(GeneratorConfig())
    period = 2
    result = solve_single_period(instance, period)
    assert result.status == "optimal"
    allocation, shortage = result.allocation, result.shortage
    assert np.all(allocation >= -1e-7)
    assert np.all(shortage >= -1e-7)
    assert np.all(allocation.sum(axis=1) <= instance.capacity[:, period] + 1e-7)
    assert np.all(allocation[~instance.compatible] == 0)
    np.testing.assert_allclose(
        allocation.sum(axis=0) + shortage, instance.demand[:, period]
    )
    value = instance.value @ allocation.sum(axis=0)
    cost = (instance.cost * allocation).sum()
    assert result.objective == pytest.approx(value - cost - instance.penalty @ shortage)


def test_invalid_period(hand_instance):
    with pytest.raises(ValueError, match="outside"):
        solve_single_period(hand_instance, period=-1)


def test_zero_demand(hand_instance):
    instance = replace(hand_instance, demand=np.zeros((1, 1)))
    result = solve_single_period(instance, require_full_service=True)
    assert result.status == "optimal"
    assert result.objective == pytest.approx(0)
    np.testing.assert_allclose(result.allocation, 0)
    np.testing.assert_allclose(result.shortage, 0)
