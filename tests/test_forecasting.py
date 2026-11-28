import numpy as np
import pytest

pytest.importorskip("sklearn")

from resource_allocation.data_generator import GeneratorConfig, generate_instance
from resource_allocation.forecasting.evaluation import (
    calibration_radii,
    forecast_metrics,
    walk_forward,
)
from resource_allocation.forecasting.models import fit_forecaster
from resource_allocation.forecasting.planning import evaluate_forecast_policy


@pytest.mark.parametrize(
    "method",
    ["naive", "seasonal_naive", "linear", "random_forest", "gradient_boosting"],
)
def test_chronological_predictions_use_strict_prefix(method):
    demand = generate_instance(GeneratorConfig(requests=3, periods=30)).demand
    forecaster = fit_forecaster(method, demand[:, :18], seed=5)
    original = walk_forward(forecaster, demand, 18, 30)
    changed = demand.copy()
    changed[:, 21:] *= 5
    altered = walk_forward(forecaster, changed, 18, 30)
    np.testing.assert_allclose(original[:, :4], altered[:, :4])
    assert np.all(original >= 0)
    if method == "naive":
        np.testing.assert_allclose(original, demand[:, 17:29])
    elif method == "seasonal_naive":
        np.testing.assert_allclose(original, demand[:, 11:23])


def test_calibration_rank_and_empirical_coverage():
    actual = np.array([[1.0, 2.0, 3.0, 4.0]])
    predicted = np.zeros_like(actual)
    radii = calibration_radii(predicted, actual, coverage=0.6)
    np.testing.assert_allclose(radii, [3])
    metrics = forecast_metrics(predicted, actual, radii)
    assert metrics["mae"] == pytest.approx(2.5)
    assert metrics["interval_coverage"] == pytest.approx(0.75)
    with pytest.raises(ValueError, match="too short"):
        calibration_radii(predicted, actual, coverage=0.9)


def test_forecast_boxes_feed_audited_allocation():
    instance = generate_instance(GeneratorConfig(resources=4, requests=3, periods=2))
    point = instance.demand * 0.5
    options = {"switching_cost": 0, "time_limit": 5}
    point_policy = evaluate_forecast_policy(instance, point, np.zeros(3), **options)
    protected = evaluate_forecast_policy(
        instance, point, instance.demand.max(axis=1), **options
    )
    assert point_policy["completed"] and protected["completed"]
    assert protected["optimal_periods"] == 2
    assert protected["satisfaction"] > point_policy["satisfaction"]
