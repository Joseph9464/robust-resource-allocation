"""Check flow constraints independently of Pyomo and solver metadata."""

import numpy as np
from numpy.typing import NDArray

from ..instance import Instance
from ..models.operational import OperationalLimits


def violations(
    instance: Instance,
    flow: NDArray[np.float64],
    shortage: NDArray[np.float64],
    *,
    limits: OperationalLimits | None = None,
    extra: NDArray[np.float64] | None = None,
    require_full_service: bool = False,
    atol: float = 1e-7,
) -> tuple[str, ...]:
    """Return names of violated constraint families for a horizon allocation."""
    if flow.shape != (*instance.compatible.shape, instance.demand.shape[1]):
        raise ValueError("flow must have shape (I, J, T)")
    if shortage.shape != instance.demand.shape:
        raise ValueError("shortage must have shape (J, T)")
    if not np.all(np.isfinite(flow)) or not np.all(np.isfinite(shortage)):
        return ("nonfinite",)
    errors = []
    if np.any(flow < -atol) or np.any(shortage < -atol):
        errors.append("nonnegative")
    if np.any(np.abs(flow[~instance.compatible]) > atol):
        errors.append("compatibility")
    if np.any(np.abs(flow.sum(axis=0) + shortage - instance.demand) > atol):
        errors.append("demand_balance")
    if require_full_service and np.any(shortage > atol):
        errors.append("full_service")

    capacity = instance.capacity.astype(float)
    if limits is not None:
        limits.validate(instance)
        if extra is None or extra.shape != capacity.shape:
            raise ValueError("extra must have shape (I, T) with operational limits")
        if not np.all(np.isfinite(extra)):
            return (*errors, "nonfinite")
        if np.any(extra < -atol) or np.any(extra > limits.extra_capacity + atol):
            errors.append("elasticity")
        capacity += extra
        if any(
            np.any((flow[:, j] > atol) & (flow[:, k] > atol))
            for j, k in limits.isolation_pairs
        ):
            errors.append("isolation")
        bandwidth = (limits.bandwidth_per_unit[:, None] * flow).sum(axis=1)
        if np.any(bandwidth > limits.bandwidth_capacity + atol):
            errors.append("bandwidth")
        required = limits.survival_fraction[:, None] * instance.demand
        if any(
            np.any(
                flow[instance.failure_domain != domain].sum(axis=0) < required - atol
            )
            for domain in np.unique(instance.failure_domain)
        ):
            errors.append("survival")
    elif extra is not None:
        raise ValueError("extra capacity requires operational limits")
    if np.any(flow.sum(axis=1) > capacity + atol):
        errors.append("capacity")
    return tuple(errors)
