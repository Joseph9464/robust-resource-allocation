"""Construct one-step features from observations preceding the forecast."""

import numpy as np
from numpy.typing import NDArray

SEASON = 7


def one_step_features(history: NDArray[np.float64]) -> NDArray[np.float64]:
    """Return one feature row per request at the next time index."""
    requests, periods = history.shape
    if periods < SEASON:
        raise ValueError(f"forecasting needs at least {SEASON} historical periods")
    angle = 2 * np.pi * periods / SEASON
    return np.column_stack(
        (
            history[:, -1],
            history[:, -2],
            history[:, -SEASON],
            history[:, -3:].mean(axis=1),
            history[:, -SEASON:].mean(axis=1),
            np.full(requests, np.sin(angle)),
            np.full(requests, np.cos(angle)),
            np.eye(requests),
        )
    )
