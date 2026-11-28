"""Independent scoring of implemented allocations and raw policy violations."""

import numpy as np
from numpy.typing import NDArray

from ..instance import Instance


def flow_metrics(
    instance: Instance,
    demand: NDArray[np.float64],
    flow: NDArray[np.float64],
    *,
    switching_cost: float,
    raw_flow: NDArray[np.float64] | None = None,
    atol: float = 1e-7,
) -> dict[str, float | int]:
    """Use realized demand, realized flow costs and realized switching charges."""
    expected_shape = (*instance.compatible.shape, instance.demand.shape[1])
    if demand.shape != instance.demand.shape or flow.shape != expected_shape:
        raise ValueError("demand and flow must have shapes (J, T) and (I, J, T)")
    if raw_flow is not None and raw_flow.shape != expected_shape:
        raise ValueError("raw flow must have shape (I, J, T)")
    served = flow.sum(axis=0)
    shortage = np.maximum(0, demand - served)
    allocation_cost = float((instance.cost[:, :, None] * flow).sum())
    shortage_cost = float((instance.penalty[:, None] * shortage).sum())
    variation = np.abs(np.diff(flow, axis=-1))
    switching_quantity = float(variation.sum())
    total_cost = allocation_cost + shortage_cost + switching_cost * switching_quantity
    gross_value = float((instance.value[:, None] * served).sum())
    total_demand = float(demand.sum())
    policy = flow if raw_flow is None else raw_flow
    capacity_rows = policy.sum(axis=1) > instance.capacity + atol
    worst_survival = np.minimum.reduce(
        [
            flow[instance.failure_domain != domain].sum(axis=0)
            for domain in np.unique(instance.failure_domain)
        ]
    )
    return {
        "net_value": gross_value - total_cost,
        "total_cost": total_cost,
        "allocation_cost": allocation_cost,
        "shortage_cost": shortage_cost,
        "switching_cost": switching_cost * switching_quantity,
        "switching_quantity": switching_quantity,
        "changed_links": int(np.count_nonzero(variation > atol)),
        "shortage": float(shortage.sum()),
        "satisfaction": float(served.sum() / total_demand) if total_demand else 1.0,
        "raw_capacity_violation_rate": float(capacity_rows.mean()),
        "raw_capacity_overload": float(
            np.maximum(0, policy.sum(axis=1) - instance.capacity).sum()
        ),
        "surviving_demand_fraction": float(worst_survival.sum() / total_demand)
        if total_demand
        else 1.0,
    }
