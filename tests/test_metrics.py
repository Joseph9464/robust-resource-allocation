from dataclasses import replace

import numpy as np
import pytest

from resource_allocation.data_generator import GeneratorConfig, generate_instance
from resource_allocation.evaluation.benchmark import Policy, score_policy
from resource_allocation.evaluation.metrics import flow_metrics


def test_realized_cost_switching_and_failure_metrics():
    instance = generate_instance(GeneratorConfig(resources=2, requests=1, periods=2))
    instance = replace(
        instance,
        value=np.array([10.0]),
        penalty=np.array([2.0]),
        cost=np.array([[1.0], [3.0]]),
        capacity=np.full((2, 2), 3.0),
        compatible=np.ones((2, 1), dtype=bool),
        failure_domain=np.array([0, 1]),
    )
    demand = np.array([[4.0, 4.0]])
    flow = np.array([[[2.0, 1.0]], [[1.0, 2.0]]])
    metrics = flow_metrics(instance, demand, flow, switching_cost=3)
    assert metrics["satisfaction"] == pytest.approx(0.75)
    assert metrics["shortage"] == pytest.approx(2)
    assert metrics["allocation_cost"] == pytest.approx(12)
    assert metrics["shortage_cost"] == pytest.approx(4)
    assert metrics["switching_cost"] == pytest.approx(6)
    assert metrics["changed_links"] == 2
    assert metrics["net_value"] == pytest.approx(38)
    assert metrics["surviving_demand_fraction"] == pytest.approx(0.25)


def test_budget_overload_reported_before_realized_dispatch_is_clipped():
    instance = generate_instance(GeneratorConfig(resources=1, requests=2, periods=1))
    instance = replace(instance, capacity=np.array([[3.0]]))
    policy = Policy("routing", np.ones((1, 2, 1)), "optimal", None, None, 0)
    row, flow = score_policy(
        instance,
        policy,
        np.array([[2.0], [4.0]]),
        switching_cost=0,
        horizon=1,
        time_limit=1,
    )
    assert row["raw_capacity_violation_rate"] == 1
    assert row["raw_capacity_overload"] == pytest.approx(3)
    assert row["shortage"] == pytest.approx(3)
    np.testing.assert_allclose(flow, [[[1.0], [2.0]]])
