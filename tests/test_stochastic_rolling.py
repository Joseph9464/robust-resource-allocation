from dataclasses import replace

import numpy as np
import pytest

from resource_allocation.algorithms.exact_solver import solve_stochastic
from resource_allocation.algorithms.rolling_horizon import solve_rolling_horizon
from resource_allocation.data_generator import GeneratorConfig, generate_instance
from resource_allocation.instance import Instance
from resource_allocation.models.stochastic import DemandScenarios, sample_scenarios


def test_stochastic_shared_reservation_and_expected_value():
    instance = Instance(
        capacity=np.array([[4.0]]),
        demand=np.array([[2.0]]),
        value=np.array([4.0]),
        penalty=np.array([1.0]),
        cost=np.array([[1.0]]),
        compatible=np.array([[True]]),
        priority=np.array([1]),
        deviation=np.array([[2.0]]),
        failure_domain=np.array([0]),
    )
    scenarios = DemandScenarios(np.array([[[1.0]], [[4.0]]]), np.array([0.75, 0.25]))
    run = solve_stochastic(instance, scenarios, switching_cost=0, reservation_cost=2)
    assert run.solution.status == "optimal"
    np.testing.assert_allclose(run.solution.allocation, [[[1]]])
    np.testing.assert_allclose(run.dispatch[:, 0, 0, 0], [1, 1])
    np.testing.assert_allclose(run.scenario_shortage[:, 0, 0], [0, 3])
    np.testing.assert_allclose(run.solution.shortage, [[0.75]])
    assert run.solution.objective == pytest.approx(0.25)

    full = solve_stochastic(
        instance,
        scenarios,
        switching_cost=0,
        reservation_cost=2,
        require_full_service=True,
    )
    np.testing.assert_allclose(full.solution.allocation, [[[4]]])
    assert full.solution.objective == pytest.approx(-2.75)
    np.testing.assert_allclose(full.dispatch[:, 0, 0, 0], [1, 4])


def test_stochastic_scenario_conservation_and_reproducibility():
    instance = generate_instance(GeneratorConfig())
    scenarios = sample_scenarios(instance, count=3, seed=5)
    repeat = sample_scenarios(instance, count=3, seed=5)
    np.testing.assert_array_equal(scenarios.demand, repeat.demand)
    run = solve_stochastic(instance, scenarios, switching_cost=1, reservation_cost=0.5)
    assert run.solution.status == "optimal"
    assert np.all(run.dispatch <= run.solution.allocation + 1e-7)
    assert np.all(run.solution.allocation.sum(axis=1) <= instance.capacity + 1e-7)
    np.testing.assert_allclose(
        run.dispatch.sum(axis=1) + run.scenario_shortage, scenarios.demand
    )


def test_rolling_decisions_do_not_depend_on_future_demand():
    instance = generate_instance(GeneratorConfig())
    realized = instance.demand.copy()
    altered = realized.copy()
    altered[:, 2:] *= 3
    options = {"horizon": 3, "switching_cost": 1}
    baseline = solve_rolling_horizon(instance, realized, **options)
    modified = solve_rolling_horizon(
        replace(instance, demand=altered), altered, **options
    )
    assert baseline.period_statuses == modified.period_statuses == ("optimal",) * 3
    np.testing.assert_allclose(
        baseline.allocation[..., :2], modified.allocation[..., :2]
    )
    np.testing.assert_allclose(baseline.shortage[..., :2], modified.shortage[..., :2])
    np.testing.assert_allclose(
        modified.allocation.sum(axis=0) + modified.shortage, altered
    )


def test_rolling_accounts_for_previous_allocation_and_terminal_step():
    instance = Instance(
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
    short = solve_rolling_horizon(
        instance, instance.demand, horizon=1, switching_cost=3
    )
    long = solve_rolling_horizon(instance, instance.demand, horizon=2, switching_cost=3)
    np.testing.assert_allclose(short.allocation, [[[1, 0]], [[0, 1]]])
    np.testing.assert_allclose(long.allocation, [[[0, 0]], [[1, 1]]])
    assert short.objective == pytest.approx(12)
    assert long.objective == pytest.approx(16)

    ended = solve_rolling_horizon(
        instance,
        2 * instance.demand,
        horizon=1,
        switching_cost=3,
        require_full_service=True,
    )
    assert ended.period_statuses == ("optimal", "infeasible")
    assert ended.allocation.shape == (2, 1, 1)
    assert ended.objective is None
