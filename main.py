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
    args = parser.parse_args()
    if args.model == "robust_budgeted" and args.gamma is None:
        parser.error("--model robust_budgeted requires --gamma")
    if args.compare_independent and args.model != "multi_period":
        parser.error("--compare-independent requires --model multi_period")
    if args.model == "greedy" and args.require_full_service:
        parser.error("greedy allows shortages")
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
    elif args.model != "inspect":
        from resource_allocation.algorithms.exact_solver import (
            evaluate_independent_plan,
            solve_multi_period,
            solve_robust_box,
            solve_robust_budgeted,
            solve_single_period,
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
