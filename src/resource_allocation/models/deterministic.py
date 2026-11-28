"""Deterministic many-to-many model on one selected period."""

from pyomo import environ as pyo

from ..instance import Instance


def build_single_period(
    instance: Instance, period: int = 0, *, require_full_service: bool = False
) -> pyo.ConcreteModel:
    """Build the nominal MILP for a zero-based period."""
    if not 0 <= period < instance.demand.shape[1]:
        raise ValueError("period is outside the instance horizon")

    capacity = instance.capacity[:, period]
    demand = instance.demand[:, period]
    model = pyo.ConcreteModel()
    model.resources = pyo.Set(initialize=range(capacity.size))
    model.requests = pyo.Set(initialize=range(demand.size))
    bounds = {
        (i, j): float(min(capacity[i], demand[j]))
        for i, j in zip(*instance.compatible.nonzero())
        if capacity[i] > 0 and demand[j] > 0
    }
    model.edges = pyo.Set(dimen=2, initialize=bounds.keys())
    model.activation = pyo.Var(model.edges, domain=pyo.Binary)
    model.allocation = pyo.Var(model.edges, domain=pyo.NonNegativeReals)
    model.shortage = pyo.Var(
        model.requests,
        domain=pyo.NonNegativeReals,
        bounds=lambda _, j: (0, 0 if require_full_service else float(demand[j])),
    )
    outgoing = {i: [] for i in model.resources}
    incoming = {j: [] for j in model.requests}
    for i, j in model.edges:
        outgoing[i].append(j)
        incoming[j].append(i)

    @model.Constraint(model.resources)
    def capacity_limit(m, i):
        if not outgoing[i]:
            return pyo.Constraint.Skip
        return sum(m.allocation[i, j] for j in outgoing[i]) <= float(capacity[i])

    @model.Constraint(model.requests)
    def demand_balance(m, j):
        return sum(m.allocation[i, j] for i in incoming[j]) + m.shortage[j] == float(
            demand[j]
        )

    @model.Constraint(model.edges)
    def activation_limit(m, i, j):
        return m.allocation[i, j] <= bounds[i, j] * m.activation[i, j]

    model.net_value = pyo.Objective(
        expr=sum(
            float(instance.value[j]) * (float(demand[j]) - model.shortage[j])
            - float(instance.penalty[j]) * model.shortage[j]
            for j in model.requests
        )
        - sum(
            float(instance.cost[i, j]) * model.allocation[i, j] for i, j in model.edges
        ),
        sense=pyo.maximize,
    )
    return model
