"""Naive and pooled regression forecasts fit on a fixed chronological prefix."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression

from .preprocessing import SEASON, one_step_features

METHODS = ("naive", "seasonal_naive", "linear", "random_forest", "gradient_boosting")


@dataclass(frozen=True)
class Forecaster:
    method: str
    requests: int
    estimator: (
        LinearRegression | RandomForestRegressor | GradientBoostingRegressor | None
    )

    def predict(self, history: NDArray[np.float64]) -> NDArray[np.float64]:
        """Predict amplitudes using only the supplied prefix."""
        if (
            history.ndim != 2
            or history.shape[0] != self.requests
            or history.shape[1] < SEASON
        ):
            raise ValueError(
                "history must match fitted requests and contain a full season"
            )
        if self.method == "naive":
            return history[:, -1].copy()
        if self.method == "seasonal_naive":
            return history[:, -SEASON].copy()
        return np.maximum(0, self.estimator.predict(one_step_features(history)))


def fit_forecaster(
    method: str, training: NDArray[np.float64], *, seed: int
) -> Forecaster:
    """Fit only on the supplied training observations."""
    if method not in METHODS:
        raise ValueError(f"unknown forecasting method: {method}")
    if (
        training.ndim != 2
        or training.shape[0] == 0
        or training.shape[1] <= SEASON
        or not np.all(np.isfinite(training) & (training >= 0))
    ):
        raise ValueError(
            "training demand must contain finite nonnegative data and exceed one season"
        )
    if method in ("naive", "seasonal_naive"):
        return Forecaster(method, training.shape[0], None)

    features = np.concatenate(
        [one_step_features(training[:, :t]) for t in range(SEASON, training.shape[1])]
    )
    targets = training[:, SEASON:].T.ravel()
    if method == "linear":
        estimator = LinearRegression()
    elif method == "random_forest":
        estimator = RandomForestRegressor(
            n_estimators=80, min_samples_leaf=4, random_state=seed
        )
    else:
        estimator = GradientBoostingRegressor(
            n_estimators=80, max_depth=2, min_samples_leaf=4, random_state=seed
        )
    estimator.fit(features, targets)
    return Forecaster(method, training.shape[0], estimator)
