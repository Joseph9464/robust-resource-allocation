from dataclasses import replace

import numpy as np
import pytest

from resource_allocation.algorithms.exact_solver import (
    absolute_integrality_gap,
    solve_multi_period,
    solve_single_period,
)
from resource_allocation.algorithms.greedy import solve_greedy
from resource_allocation.data_generator import GeneratorConfig, generate_instance


@pytest.mark.parametrize("seed", [0, 42, 90])
def test_nominal_bound_and_independent_greedy_feasibility(seed):
    instance = generate_instance(GeneratorConfig(seed=seed))
    period = 1
    greedy = solve_greedy(instance, period)
    integer = solve_single_period(instance, period)
    lp = solve_single_period(instance, period, relax_integrality=True)

    assert np.all(greedy.allocation >= 0)
    assert np.all(greedy.shortage >= 0)
    assert np.all(greedy.allocation[~instance.compatible] == 0)
    assert np.all(greedy.allocation.sum(axis=1) <= instance.capacity[:, period] + 1e-7)
    served = greedy.allocation.sum(axis=0)
    np.testing.assert_allclose(served + greedy.shortage, instance.demand[:, period])
    assert greedy.objective == pytest.approx(
        instance.value @ served
        - (instance.cost * greedy.allocation).sum()
        - instance.penalty @ greedy.shortage
    )
    assert integer.status == lp.status == "optimal"
    assert greedy.objective <= integer.objective + 1e-7
    assert lp.best_bound == pytest.approx(lp.objective)
    assert lp.best_bound >= integer.objective - 1e-7
    assert absolute_integrality_gap(integer, lp) == pytest.approx(0, abs=1e-7)
    assert lp.mip_gap is None
    assert absolute_integrality_gap(replace(integer, status="maxTimeLimit"), lp) is None


def test_greedy_prioritizes_requests_and_can_be_suboptimal():
    instance = generate_instance(GeneratorConfig(resources=1, requests=2, periods=1))
    instance = replace(
        instance,
        capacity=np.array([[1.0]]),
        demand=np.ones((2, 1)),
        value=np.array([2.0, 10.0]),
        penalty=np.zeros(2),
        cost=np.zeros((1, 2)),
        priority=np.array([3, 1]),
    )
    greedy = solve_greedy(instance)
    np.testing.assert_allclose(greedy.allocation, [[1, 0]])
    assert greedy.objective == pytest.approx(2)
    assert solve_single_period(instance).objective == pytest.approx(10)


def test_joint_relaxation_has_valid_upper_bound():
    instance = generate_instance(GeneratorConfig())
    exact = solve_multi_period(instance, switching_cost=1)
    lp = solve_multi_period(instance, switching_cost=1, relax_integrality=True)
    assert exact.status == lp.status == "optimal"
    assert lp.best_bound >= exact.objective - 1e-7
    assert absolute_integrality_gap(exact, lp) == pytest.approx(0, abs=1e-7)
