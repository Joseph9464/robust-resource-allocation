"""Inspect or solve synthetic allocation instances."""

import argparse
import json
from dataclasses import asdict

from resource_allocation.data_generator import GeneratorConfig, generate_instance


def main() -> None:
    """Print reproducibility metadata and aggregate quantities by period."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--instance",
        choices=("small", "medium", "large", "extra-large"),
        default="small",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--uncertainty", type=float, default=0.2)
    parser.add_argument(
        "--model",
        choices=(
            "inspect",
            "deterministic",
            "multi_period",
            "robust_box",
            "robust_budgeted",
            "stochastic",
            "rolling_horizon",
            "local_search",
            "greedy",
            "linear_relaxation",
        ),
        default="inspect",
    )
    parser.add_argument(
        "--period", type=int, default=0, help="Zero-based period to solve"
    )
    parser.add_argument("--time-limit", type=float, help="HiGHS time limit in seconds")
    parser.add_argument("--require-full-service", action="store_true")
    parser.add_argument("--switching-cost", type=float, default=1.0)
    parser.add_argument("--compare-independent", action="store_true")
    parser.add_argument("--gamma", type=float, help="Per-period uncertainty budget")
    parser.add_argument("--horizon", type=int, default=3)
    parser.add_argument("--scenario-count", type=int, default=5)
    parser.add_argument("--scenario-seed", type=int, default=123)
    parser.add_argument("--reservation-cost", type=float, default=0.5)
    parser.add_argument("--max-moves", type=int, default=5)
    args = parser.parse_args()
    if args.model == "robust_budgeted" and args.gamma is None:
        parser.error("--model robust_budgeted requires --gamma")
    if args.compare_independent and args.model != "multi_period":
        parser.error("--compare-independent requires --model multi_period")
    if args.model in ("greedy", "local_search") and args.require_full_service:
        parser.error(f"{args.model} allows shortages")
    sizes = {
        "small": (5, 10, 3),
        "medium": (20, 50, 7),
        "large": (50, 200, 14),
        "extra-large": (100, 500, 30),
    }
    try:
        config = GeneratorConfig(
            *sizes[args.instance], seed=args.seed, uncertainty=args.uncertainty
        )
    except ValueError as error:
        parser.error(str(error))

    instance = generate_instance(config)
    payload = {
        "instance": args.instance,
        "seed": config.seed,
        "uncertainty": config.uncertainty,
        "resources": config.resources,
        "requests": config.requests,
        "periods": config.periods,
        "capacity_per_period": instance.capacity.sum(axis=0).tolist(),
        "demand_per_period": instance.demand.sum(axis=0).tolist(),
    }
    if args.model == "greedy":
        from resource_allocation.algorithms.greedy import solve_greedy

        try:
            greedy = solve_greedy(instance, args.period)
        except ValueError as error:
            parser.error(str(error))
        payload["solution"] = {
            "period": args.period,
            "status": "feasible",
            "objective": greedy.objective,
            "solve_seconds": greedy.solve_seconds,
            "allocation": greedy.allocation.tolist(),
            "shortage": greedy.shortage.tolist(),
        }
    elif args.model == "local_search":
        from resource_allocation.algorithms.local_search import solve_local_search

        try:
            local = solve_local_search(
                instance, switching_cost=args.switching_cost, max_moves=args.max_moves
            )
        except ValueError as error:
            parser.error(str(error))
        payload["solution"] = {
            "status": "feasible",
            "switching_cost_rate": args.switching_cost,
            "objective": local.objective,
            "initial_objective": local.initial_objective,
            "accepted_moves": local.accepted_moves,
            "allocation": local.allocation.tolist(),
            "shortage": local.shortage.tolist(),
            "solve_seconds": local.solve_seconds,
        }
    elif args.model == "rolling_horizon":
        from resource_allocation.algorithms.rolling_horizon import solve_rolling_horizon
        from resource_allocation.models.stochastic import sample_scenarios

        try:
            realized = sample_scenarios(
                instance, count=1, seed=args.scenario_seed
            ).demand[0]
            rolling = solve_rolling_horizon(
                instance,
                realized,
                horizon=args.horizon,
                switching_cost=args.switching_cost,
                require_full_service=args.require_full_service,
                time_limit=args.time_limit,
            )
        except ValueError as error:
            parser.error(str(error))
        payload["solution"] = {
            "horizon": args.horizon,
            "scenario_seed": args.scenario_seed,
            "switching_cost_rate": args.switching_cost,
            "period_statuses": rolling.period_statuses,
            "periods_implemented": rolling.allocation.shape[-1],
            "observed_demand": realized.tolist(),
            "objective": rolling.objective,
            "allocation": rolling.allocation.tolist(),
            "shortage": rolling.shortage.tolist(),
            "solve_seconds": rolling.solve_seconds,
        }
    elif args.model != "inspect":
        from resource_allocation.algorithms.exact_solver import (
            evaluate_independent_plan,
            solve_multi_period,
            solve_robust_box,
            solve_robust_budgeted,
            solve_single_period,
            solve_stochastic,
        )

        solve_options = {
            "require_full_service": args.require_full_service,
            "time_limit": args.time_limit,
        }
        try:
            if args.model in ("deterministic", "linear_relaxation"):
                result = solve_single_period(
                    instance,
                    args.period,
                    relax_integrality=args.model == "linear_relaxation",
                    **solve_options,
                )
                solution_context = {"period": args.period}
            elif args.model == "robust_budgeted":
                robust = solve_robust_budgeted(
                    instance,
                    gamma=args.gamma,
                    switching_cost=args.switching_cost,
                    **solve_options,
                )
                result = robust.solution
                solution_context = {
                    "gamma": args.gamma,
                    "switching_cost_rate": args.switching_cost,
                    "allocation_kind": "nominal_flow",
                    "shortage_kind": "nominal",
                    "routing": robust.routing.tolist()
                    if robust.routing is not None
                    else None,
                }
            elif args.model == "stochastic":
                from resource_allocation.models.stochastic import sample_scenarios

                scenarios = sample_scenarios(
                    instance, count=args.scenario_count, seed=args.scenario_seed
                )
                stochastic = solve_stochastic(
                    instance,
                    scenarios,
                    switching_cost=args.switching_cost,
                    reservation_cost=args.reservation_cost,
                    **solve_options,
                )
                result = stochastic.solution
                solution_context = {
                    "scenario_seed": args.scenario_seed,
                    "scenario_count": args.scenario_count,
                    "scenario_probabilities": scenarios.probabilities.tolist(),
                    "reservation_cost_rate": args.reservation_cost,
                    "switching_cost_rate": args.switching_cost,
                    "allocation_kind": "shared_reservations",
                    "shortage_kind": "expected",
                    "scenario_dispatch": stochastic.dispatch.tolist()
                    if stochastic.dispatch is not None
                    else None,
                    "scenario_shortage": stochastic.scenario_shortage.tolist()
                    if stochastic.scenario_shortage is not None
                    else None,
                }
            else:
                solve = (
                    solve_robust_box
                    if args.model == "robust_box"
                    else solve_multi_period
                )
                result = solve(
                    instance, switching_cost=args.switching_cost, **solve_options
                )
                solution_context = {"switching_cost_rate": args.switching_cost}
                if args.model == "robust_box":
                    solution_context["allocation_kind"] = "reserved_capacity"
                    solution_context["shortage_kind"] = "worst_case"
                    solution_context["upper_demand_per_period"] = (
                        (instance.demand + instance.deviation).sum(axis=0).tolist()
                    )
                if args.compare_independent:
                    payload["independent_plan"] = asdict(
                        evaluate_independent_plan(
                            instance,
                            switching_cost=args.switching_cost,
                            **solve_options,
                        )
                    )
        except ValueError as error:
            parser.error(str(error))
        payload["solution"] = {
            **solution_context,
            "status": result.status,
            "objective": result.objective,
            "best_bound": result.best_bound,
            "mip_gap": result.mip_gap,
            "solve_seconds": result.solve_seconds,
            "allocation": result.allocation.tolist()
            if result.allocation is not None
            else None,
            "shortage": result.shortage.tolist()
            if result.shortage is not None
            else None,
        }
    print(json.dumps(payload, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
