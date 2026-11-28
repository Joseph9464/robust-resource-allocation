"""Link nominal period models with a cost on changes in allocated quantities."""

from math import isfinite

import numpy as np
from numpy.typing import NDArray
from pyomo import environ as pyo

from ..instance import Instance
from .deterministic import build_single_period


def build_multi_period(
    instance: Instance,
    *,
    switching_cost: float,
    require_full_service: bool = False,
    initial_allocation: NDArray[np.float64] | None = None,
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

    initial_change = 0
    if initial_allocation is not None:
        if initial_allocation.shape != instance.compatible.shape or not np.all(
            np.isfinite(initial_allocation) & (initial_allocation >= 0)
        ):
            raise ValueError(
                "initial allocation must be finite, nonnegative and shaped (I, J)"
            )
        if switching_cost:
            first = model.period[0]
            model.initial_change = pyo.Var(first.edges, domain=pyo.NonNegativeReals)

            @model.Constraint(first.edges)
            def initial_increase(m, i, j):
                return m.initial_change[i, j] >= first.allocation[i, j] - float(
                    initial_allocation[i, j]
                )

            @model.Constraint(first.edges)
            def initial_decrease(m, i, j):
                return (
                    m.initial_change[i, j]
                    >= float(initial_allocation[i, j]) - first.allocation[i, j]
                )

            initial_change = sum(model.initial_change.values()) + sum(
                float(initial_allocation[edge])
                for edge in zip(*np.nonzero(initial_allocation))
                if edge not in first.edges
            )

    model.net_value = pyo.Objective(
        expr=sum(model.period[t].net_value.expr for t in model.periods)
        - switching_cost * (sum(model.change.values()) + initial_change),
        sense=pyo.maximize,
    )
    return model
