"""Exact box counterpart for fixed reservations and adaptive service."""

from dataclasses import replace

import numpy as np
from numpy.typing import NDArray
from pyomo import environ as pyo

from ..instance import Instance
from .multi_period import build_multi_period


def build_robust_box(
    instance: Instance,
    *,
    switching_cost: float,
    require_full_service: bool = False,
    initial_allocation: NDArray[np.float64] | None = None,
) -> pyo.ConcreteModel:
    """Reserve compatible capacity against simultaneous upper demand bounds."""
    upper = instance.demand + instance.deviation
    model = build_multi_period(
        replace(instance, demand=upper),
        switching_cost=switching_cost,
        require_full_service=require_full_service,
        initial_allocation=initial_allocation,
    )
    if not np.any(instance.deviation):
        return model

    requests = range(instance.demand.shape[0])
    model.nominal_service = pyo.Var(
        requests,
        model.periods,
        bounds=lambda _, j, t: (0, float(instance.demand[j, t])),
    )

    @model.Constraint(requests, model.periods)
    def service_within_reservation(m, j, t):
        reserved = float(upper[j, t]) - m.period[t].shortage[j]
        return m.nominal_service[j, t] <= reserved

    # Replace upper-endpoint service revenue with nominal delivered value.
    correction = sum(
        float(instance.value[j])
        * (
            model.nominal_service[j, t]
            - float(upper[j, t])
            + model.period[t].shortage[j]
        )
        for j in requests
        for t in model.periods
    )
    model.net_value.set_value(model.net_value.expr + correction)
    return model


def dispatch_reserved(
    reservation: NDArray[np.float64], demand: NDArray[np.float64]
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Dispatch proportionally across reserved links after demand is observed."""
    if reservation.ndim != 3 or demand.shape != reservation.shape[1:]:
        raise ValueError("expected reservation (I, J, T) and demand (J, T)")
    if not (np.all(np.isfinite(reservation)) and np.all(np.isfinite(demand))):
        raise ValueError("reservation and demand must be finite")
    if np.any(reservation < 0) or np.any(demand < 0):
        raise ValueError("reservation and demand must be nonnegative")

    reserved = reservation.sum(axis=0)
    served = np.minimum(reserved, demand)
    fraction = np.divide(
        served, reserved, out=np.zeros_like(served, dtype=float), where=reserved > 0
    )
    return reservation * fraction, demand - served
