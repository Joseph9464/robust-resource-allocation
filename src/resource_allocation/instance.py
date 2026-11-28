"""Nominal instance data and dimensional validation."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, eq=False)
class Instance:
    """Arrays indexed by resource i, request j and period t."""

    capacity: NDArray[np.float64]  # (I, T), quantity units
    demand: NDArray[np.float64]  # (J, T), quantity units
    value: NDArray[np.float64]  # (J,), currency per served unit
    penalty: NDArray[np.float64]  # (J,), currency per unmet unit
    cost: NDArray[np.float64]  # (I, J), currency per allocated unit
    compatible: NDArray[np.bool_]  # (I, J)
    priority: NDArray[np.int64]  # (J,), ordinal levels 1 to 3
    deviation: NDArray[np.float64]  # (J, T), upper demand deviations
    failure_domain: NDArray[np.int64]  # (I,), nonnegative labels

    def __post_init__(self) -> None:
        if self.capacity.ndim != 2 or self.demand.ndim != 2:
            raise ValueError("capacity and demand must be two-dimensional")
        resources, periods = self.capacity.shape
        requests, demand_periods = self.demand.shape
        if min(resources, requests, periods) < 1 or periods != demand_periods:
            raise ValueError(
                "instance dimensions must be positive with a common horizon"
            )

        quantities = {
            "capacity": (resources, periods),
            "demand": (requests, periods),
            "value": (requests,),
            "penalty": (requests,),
            "cost": (resources, requests),
            "deviation": (requests, periods),
        }
        for name, shape in quantities.items():
            data = getattr(self, name)
            if data.shape != shape:
                raise ValueError(f"{name} must have shape {shape}")
            if data.dtype.kind not in "fiu" or not np.all(
                np.isfinite(data) & (data >= 0)
            ):
                raise ValueError(f"{name} must contain finite, nonnegative numbers")

        if (
            self.compatible.shape != (resources, requests)
            or self.compatible.dtype.kind != "b"
        ):
            raise ValueError("compatible must be a boolean array of shape (I, J)")
        if (
            self.priority.shape != (requests,)
            or self.priority.dtype.kind not in "iu"
            or not np.all((1 <= self.priority) & (self.priority <= 3))
        ):
            raise ValueError("priority must specify one integer in [1, 3] per request")
        if (
            self.failure_domain.shape != (resources,)
            or self.failure_domain.dtype.kind not in "iu"
            or np.any(self.failure_domain < 0)
        ):
            raise ValueError(
                "failure_domain must specify one nonnegative integer per resource"
            )
