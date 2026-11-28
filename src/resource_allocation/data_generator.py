"""Synthetic capacity, demand, economics and compatibility data."""

from dataclasses import dataclass

import numpy as np

from .instance import Instance


@dataclass(frozen=True)
class GeneratorConfig:
    """Dimensions and controls for the synthetic data distribution."""

    resources: int = 5
    requests: int = 10
    periods: int = 3
    seed: int = 42
    uncertainty: float = 0.2

    def __post_init__(self) -> None:
        if any(
            type(size) is not int or size < 1
            for size in (self.resources, self.requests, self.periods)
        ):
            raise ValueError(
                "resources, requests and periods must be positive integers"
            )
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a nonnegative integer")
        if not np.isfinite(self.uncertainty) or not 0 <= self.uncertainty <= 1:
            raise ValueError("uncertainty must be in [0, 1]")


def generate_instance(config: GeneratorConfig) -> Instance:
    """Generate one instance without changing NumPy's shared random state."""
    rng = np.random.default_rng(config.seed)
    resources, requests, periods = config.resources, config.requests, config.periods

    seasonal = 1 + 0.2 * np.sin(2 * np.pi * np.arange(periods) / 7)
    groups = np.arange(requests) % 3
    shared_shocks = rng.uniform(0.8, 1.2, size=(3, periods))
    local_shocks = rng.uniform(0.9, 1.1, size=(requests, periods))
    demand = rng.uniform(4, 12, size=(requests, 1)) * seasonal
    demand *= shared_shocks[groups] * local_shocks

    # Scale average aggregate capacity with the number of requests.
    resource_scale = 8 * requests / resources
    capacity = resource_scale * rng.uniform(0.65, 1.35, size=(resources, 1))
    capacity = capacity * rng.uniform(0.85, 1.15, size=(resources, periods))
    compatible = rng.random((resources, requests)) < 0.7
    missing = np.flatnonzero(~compatible.any(axis=0))
    compatible[rng.integers(resources, size=missing.size), missing] = True

    priority = rng.integers(1, 4, size=requests)
    return Instance(
        capacity=capacity,
        demand=demand,
        value=rng.uniform(2, 5, size=requests),
        penalty=priority * rng.uniform(0.5, 1.5, size=requests),
        cost=rng.uniform(0.2, 2.0, size=(resources, requests)),
        compatible=compatible,
        priority=priority,
        deviation=config.uncertainty * demand,
        failure_domain=rng.integers(min(3, resources), size=resources),
    )
