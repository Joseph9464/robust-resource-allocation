"""Rolling-origin predictions and held-out residual calibration."""

from math import ceil

import numpy as np
from numpy.typing import NDArray

from .models import Forecaster


def walk_forward(
    forecaster: Forecaster, demand: NDArray[np.float64], start: int, stop: int
) -> NDArray[np.float64]:
    """Forecast each target before its observation, keeping the estimator frozen."""
    if not 0 <= start < stop <= demand.shape[1]:
        raise ValueError(
            "evaluation interval must be nonempty and within demand history"
        )
    return np.column_stack(
        [forecaster.predict(demand[:, :t]) for t in range(start, stop)]
    )


def calibration_radii(
    predicted: NDArray[np.float64], actual: NDArray[np.float64], *, coverage: float
) -> NDArray[np.float64]:
    """Compute a per-request empirical residual radius using a finite-sample rank."""
    if (
        predicted.shape != actual.shape
        or predicted.ndim != 2
        or predicted.shape[1] < 1
        or not 0 < coverage < 1
    ):
        raise ValueError(
            "calibration needs matched (J, T) arrays and coverage in (0, 1)"
        )
    count = predicted.shape[1]
    rank = ceil((count + 1) * coverage)
    if rank > count:
        raise ValueError("calibration window is too short for the requested coverage")
    errors = np.abs(predicted - actual)
    return np.partition(errors, rank - 1, axis=1)[:, rank - 1]


def forecast_metrics(
    predicted: NDArray[np.float64],
    actual: NDArray[np.float64],
    radii: NDArray[np.float64],
) -> dict[str, float]:
    """Measure aggregate point error and empirical central interval coverage."""
    error = predicted - actual
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "interval_coverage": float((np.abs(error) <= radii[:, None]).mean()),
        "mean_interval_width": float(
            (
                predicted + radii[:, None] - np.maximum(0, predicted - radii[:, None])
            ).mean()
        ),
    }
