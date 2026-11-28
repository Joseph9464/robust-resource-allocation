"""Budgeted demand uncertainty with fixed routing fractions."""

from math import isfinite

from pyomo import environ as pyo

from ..instance import Instance
from .multi_period import build_multi_period


def build_robust_budgeted(
    instance: Instance,
    *,
    gamma: float,
    switching_cost: float,
    require_full_service: bool = False,
) -> pyo.ConcreteModel:
    """Dualize worst-case capacity and shortage rows for each period."""
    resources, requests = instance.compatible.shape
    if not isfinite(gamma) or not 0 <= gamma <= requests:
        raise ValueError(f"gamma must be finite and in [0, {requests}]")

    model = build_multi_period(
        instance,
        switching_cost=switching_cost,
        require_full_service=require_full_service,
    )
    upper = instance.demand.astype(float) + instance.deviation
    edges = [
        (int(i), int(j), t)
        for i, j in zip(*instance.compatible.nonzero())
        for t in model.periods
        if instance.capacity[i, t] > 0
        and (instance.demand[j, t] > 0 or (gamma > 0 and upper[j, t] > 0))
    ]
    incoming = {(j, t): [] for j in range(requests) for t in model.periods}
    outgoing = {(i, t): [] for i in range(resources) for t in model.periods}
    for i, j, t in edges:
        incoming[j, t].append(i)
        outgoing[i, t].append(j)

    model.routing_edges = pyo.Set(dimen=3, initialize=edges)
    model.routing = pyo.Var(model.routing_edges, bounds=(0, 1))
    model.requests = pyo.RangeSet(0, requests - 1)

    @model.Expression(model.requests, model.periods)
    def unserved_fraction(m, j, t):
        return 1 - sum(m.routing[i, j, t] for i in incoming[j, t])

    @model.Constraint(model.requests, model.periods)
    def routing_balance(m, j, t):
        mandatory = require_full_service and (
            instance.demand[j, t] > 0 or (gamma > 0 and upper[j, t] > 0)
        )
        if not incoming[j, t]:
            return pyo.Constraint.Infeasible if mandatory else pyo.Constraint.Skip
        if mandatory:
            return m.unserved_fraction[j, t] == 0
        return m.unserved_fraction[j, t] >= 0

    model.nominal_edges = pyo.Set(
        dimen=3,
        initialize=[(i, j, t) for i, j, t in edges if instance.demand[j, t] > 0],
    )

    @model.Constraint(model.nominal_edges)
    def nominal_routing(m, i, j, t):
        return (
            m.period[t].allocation[i, j]
            == float(instance.demand[j, t]) * m.routing[i, j, t]
        )

    if gamma == 0 or not instance.deviation.any():
        return model

    uncertain_edges = [(i, j, t) for i, j, t in edges if instance.deviation[j, t] > 0]
    uncertain_requests = [
        (j, t)
        for j in range(requests)
        for t in model.periods
        if instance.deviation[j, t] > 0 and instance.penalty[j] > 0
    ]
    model.uncertain_edges = pyo.Set(dimen=3, initialize=uncertain_edges)
    model.uncertain_requests = pyo.Set(dimen=2, initialize=uncertain_requests)
    model.resources = pyo.RangeSet(0, resources - 1)
    model.capacity_budget = pyo.Var(
        model.resources, model.periods, domain=pyo.NonNegativeReals
    )
    model.capacity_excess = pyo.Var(model.uncertain_edges, domain=pyo.NonNegativeReals)
    model.penalty_budget = pyo.Var(model.periods, domain=pyo.NonNegativeReals)
    model.penalty_excess = pyo.Var(
        model.uncertain_requests, domain=pyo.NonNegativeReals
    )

    @model.Constraint(model.uncertain_edges)
    def capacity_dual(m, i, j, t):
        return (
            m.capacity_budget[i, t] + m.capacity_excess[i, j, t]
            >= float(instance.deviation[j, t]) * m.routing[i, j, t]
        )

    @model.Constraint(model.resources, model.periods)
    def protected_capacity(m, i, t):
        period = m.period[t]
        nominal = sum(
            period.allocation[i, j] for j in outgoing[i, t] if (i, j) in period.edges
        )
        protection = gamma * m.capacity_budget[i, t] + sum(
            m.capacity_excess[i, j, t]
            for j in outgoing[i, t]
            if (i, j, t) in m.uncertain_edges
        )
        return nominal + protection <= float(instance.capacity[i, t])

    @model.Constraint(model.uncertain_requests)
    def penalty_dual(m, j, t):
        return (
            m.penalty_budget[t] + m.penalty_excess[j, t]
            >= float(instance.deviation[j, t] * instance.penalty[j])
            * m.unserved_fraction[j, t]
        )

    surcharge = gamma * sum(model.penalty_budget.values()) + sum(
        model.penalty_excess.values()
    )
    model.net_value.set_value(model.net_value.expr - surcharge)
    return model
