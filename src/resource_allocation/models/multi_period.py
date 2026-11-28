"""Link nominal period models with a cost on changes in allocated quantities."""

from math import isfinite

from pyomo import environ as pyo

from ..instance import Instance
from .deterministic import build_single_period


def build_multi_period(
    instance: Instance, *, switching_cost: float, require_full_service: bool = False
) -> pyo.ConcreteModel:
    """Build a joint plan with a currency cost per unit of edge-flow change."""
    if not isfinite(switching_cost) or switching_cost < 0:
        raise ValueError("switching cost must be finite and nonnegative")
    model = pyo.ConcreteModel()
    horizon = instance.demand.shape[1]
    model.periods = pyo.RangeSet(0, horizon - 1)

    @model.Block(model.periods)
    def period(block, t):
        block.transfer_attributes_from(
            build_single_period(instance, t, require_full_service=require_full_service)
        )
        block.net_value.deactivate()

    model.transitions = pyo.Set(
        dimen=3,
        initialize=[
            (i, j, t)
            for t in range(1, horizon)
            for i, j in sorted(
                set(model.period[t - 1].edges) | set(model.period[t].edges)
            )
        ]
        if switching_cost
        else [],
    )
    model.change = pyo.Var(model.transitions, domain=pyo.NonNegativeReals)

    def flow_difference(i, j, t):
        edge = (i, j)
        after = model.period[t].allocation
        before = model.period[t - 1].allocation
        return (after[edge] if edge in after.index_set() else 0) - (
            before[edge] if edge in before.index_set() else 0
        )

    @model.Constraint(model.transitions)
    def increases(m, i, j, t):
        return m.change[i, j, t] >= flow_difference(i, j, t)

    @model.Constraint(model.transitions)
    def decreases(m, i, j, t):
        return m.change[i, j, t] >= -flow_difference(i, j, t)

    model.net_value = pyo.Objective(
        expr=sum(model.period[t].net_value.expr for t in model.periods)
        - switching_cost * sum(model.change.values()),
        sense=pyo.maximize,
    )
    return model
