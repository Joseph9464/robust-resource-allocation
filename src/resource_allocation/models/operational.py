"""Isolation, failure-domain protection, bandwidth and elastic capacity."""

from dataclasses import dataclass, replace

import numpy as np
from numpy.typing import NDArray
from pyomo import environ as pyo

from ..instance import Instance
from .multi_period import build_multi_period


@dataclass(frozen=True, eq=False)
class OperationalLimits:
    """Operational limits in quantity, bandwidth and currency units."""

    isolation_pairs: tuple[tuple[int, int], ...]
    survival_fraction: NDArray[
        np.float64
    ]  # (J,), share of demand after any one domain fails
    bandwidth_per_unit: NDArray[np.float64]  # (J,)
    bandwidth_capacity: NDArray[np.float64]  # (I, T)
    extra_capacity: NDArray[np.float64]  # (I, T)
    extra_unit_cost: NDArray[np.float64]  # (I, T)

    def validate(self, instance: Instance) -> None:
        requests = instance.demand.shape[0]
        for name in (
            "survival_fraction",
            "bandwidth_per_unit",
            "bandwidth_capacity",
            "extra_capacity",
            "extra_unit_cost",
        ):
            data = getattr(self, name)
            shape = (
                (requests,)
                if name in ("survival_fraction", "bandwidth_per_unit")
                else instance.capacity.shape
            )
            if data.shape != shape or not np.all(np.isfinite(data) & (data >= 0)):
                raise ValueError(
                    f"{name} must be finite, nonnegative and shaped {shape}"
                )
        if np.any(self.survival_fraction > 1):
            raise ValueError("survival_fraction must be in [0, 1]")
        for first, second in self.isolation_pairs:
            if not 0 <= first < second < requests:
                raise ValueError("isolation pairs must satisfy 0 <= first < second < J")


def build_operational(
    instance: Instance,
    limits: OperationalLimits,
    *,
    switching_cost: float,
    require_full_service: bool = False,
) -> pyo.ConcreteModel:
    """Build a deterministic horizon with an explicit capacity purchase decision."""
    limits.validate(instance)
    model = build_multi_period(
        replace(
            instance, capacity=instance.capacity.astype(float) + limits.extra_capacity
        ),
        switching_cost=switching_cost,
        require_full_service=require_full_service,
    )
    resources, requests = instance.compatible.shape
    model.resources = pyo.RangeSet(0, resources - 1)
    model.requests = pyo.RangeSet(0, requests - 1)
    model.domains = pyo.Set(initialize=np.unique(instance.failure_domain).tolist())
    model.extra = pyo.Var(
        model.resources,
        model.periods,
        bounds=lambda _, i, t: (0, float(limits.extra_capacity[i, t])),
    )
    model.isolation = pyo.ConstraintList()
    outgoing = {(i, t): [] for i in model.resources for t in model.periods}
    incoming = {(j, t): [] for j in model.requests for t in model.periods}
    for t in model.periods:
        period = model.period[t]
        period.capacity_limit.deactivate()
        for i, j in period.edges:
            outgoing[i, t].append(j)
            incoming[j, t].append(i)
        for i in model.resources:
            for j, k in limits.isolation_pairs:
                if (i, j) in period.edges and (i, k) in period.edges:
                    model.isolation.add(
                        period.activation[i, j] + period.activation[i, k] <= 1
                    )

    @model.Constraint(model.resources, model.periods)
    def elastic_capacity(m, i, t):
        return sum(m.period[t].allocation[i, j] for j in outgoing[i, t]) <= (
            float(instance.capacity[i, t]) + m.extra[i, t]
        )

    @model.Constraint(model.resources, model.periods)
    def bandwidth(m, i, t):
        if not outgoing[i, t]:
            return pyo.Constraint.Skip
        return sum(
            float(limits.bandwidth_per_unit[j]) * m.period[t].allocation[i, j]
            for j in outgoing[i, t]
        ) <= float(limits.bandwidth_capacity[i, t])

    @model.Constraint(model.requests, model.periods, model.domains)
    def survival(m, j, t, failed):
        required = float(limits.survival_fraction[j] * instance.demand[j, t])
        if required == 0:
            return pyo.Constraint.Skip
        surviving = [i for i in incoming[j, t] if instance.failure_domain[i] != failed]
        if not surviving:
            return pyo.Constraint.Infeasible
        return sum(m.period[t].allocation[i, j] for i in surviving) >= required

    model.net_value.set_value(
        model.net_value.expr
        - sum(
            float(limits.extra_unit_cost[i, t]) * model.extra[i, t]
            for i in model.resources
            for t in model.periods
        )
    )
    return model
