"""Two-stage stochastic planning with shared reservations and scenario recourse."""

from dataclasses import dataclass, replace
from math import isfinite

import numpy as np
from numpy.typing import NDArray
from pyomo import environ as pyo

from ..instance import Instance
from .multi_period import build_multi_period


@dataclass(frozen=True, eq=False)
class DemandScenarios:
    """Demand arrays (S, J, T) and a strictly positive probability per scenario."""

    demand: NDArray[np.float64]
    probabilities: NDArray[np.float64]

    def __post_init__(self) -> None:
        if self.demand.ndim != 3 or min(self.demand.shape) < 1:
            raise ValueError("scenario demand must have nonempty shape (S, J, T)")
        if not np.all(np.isfinite(self.demand) & (self.demand >= 0)):
            raise ValueError("scenario demand must be finite and nonnegative")
        if (
            self.probabilities.shape != (self.demand.shape[0],)
            or not np.all(np.isfinite(self.probabilities) & (self.probabilities > 0))
            or not np.isclose(self.probabilities.sum(), 1, rtol=0, atol=1e-12)
        ):
            raise ValueError("scenario probabilities must be positive and sum to one")


def sample_scenarios(instance: Instance, *, count: int, seed: int) -> DemandScenarios:
    """Sample equiprobable trajectories with independent bounded shocks."""
    if type(count) is not int or count < 1:
        raise ValueError("scenario count must be a positive integer")
    shocks = np.random.default_rng(seed).uniform(
        -1, 1, size=(count, *instance.demand.shape)
    )
    demand = np.maximum(0, instance.demand + shocks * instance.deviation)
    return DemandScenarios(demand, np.full(count, 1 / count))


def build_stochastic(
    instance: Instance,
    scenarios: DemandScenarios,
    *,
    switching_cost: float,
    reservation_cost: float,
    require_full_service: bool = False,
) -> pyo.ConcreteModel:
    """Create one first-stage reservation and one dispatch problem per scenario."""
    if scenarios.demand.shape[1:] != instance.demand.shape:
        raise ValueError("scenario demand does not match the instance dimensions")
    if not isfinite(reservation_cost) or reservation_cost < 0:
        raise ValueError("reservation cost must be finite and nonnegative")

    model = pyo.ConcreteModel()
    model.scenarios = pyo.RangeSet(0, len(scenarios.probabilities) - 1)
    model.reservation = pyo.Block()
    upper = scenarios.demand.max(axis=0)
    model.reservation.transfer_attributes_from(
        build_multi_period(
            replace(instance, demand=upper), switching_cost=switching_cost
        )
    )
    model.reservation.net_value.deactivate()

    @model.Block(model.scenarios)
    def dispatch(block, s):
        block.transfer_attributes_from(
            build_multi_period(
                replace(instance, demand=scenarios.demand[s]),
                switching_cost=0,
                require_full_service=require_full_service,
            )
        )
        block.net_value.deactivate()
        block.links = pyo.Set(
            dimen=3,
            initialize=[
                (i, j, t) for t in block.periods for i, j in block.period[t].edges
            ],
        )

        @block.Constraint(block.links)
        def within_reservation(b, i, j, t):
            return (
                b.period[t].allocation[i, j]
                <= model.reservation.period[t].allocation[i, j]
            )

    reserved = sum(
        sum(model.reservation.period[t].allocation.values())
        for t in model.reservation.periods
    )
    model.net_value = pyo.Objective(
        expr=sum(
            float(scenarios.probabilities[s]) * model.dispatch[s].net_value.expr
            for s in model.scenarios
        )
        - reservation_cost * reserved
        - switching_cost * sum(model.reservation.change.values()),
        sense=pyo.maximize,
    )
    return model
