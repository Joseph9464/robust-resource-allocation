"""Run one-factor sensitivity studies and a deterministic size ladder."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from resource_allocation.algorithms.exact_solver import (
    solve_multi_period,
    solve_operational,
)
from resource_allocation.data_generator import GeneratorConfig, generate_instance
from resource_allocation.evaluation.benchmark import fit_policy, score_policy
from resource_allocation.evaluation.metrics import flow_metrics
from resource_allocation.models.operational import OperationalLimits
from resource_allocation.models.stochastic import sample_scenarios


def solve_grid(config: dict) -> list[dict]:
    rows = []
    factors = {
        "uncertainty": ("robust_box", [0, 0.2, 0.4]),
        "gamma": ("robust_budgeted", [0, 0.5, 2, 5, 10]),
        "resources": ("deterministic", [3, 5, 10]),
        "requests": ("deterministic", [5, 10, 20]),
        "periods": ("deterministic", [1, 3, 7]),
        "switching_cost": ("deterministic", [0, 1, 3]),
        "capacity_scale": ("deterministic", [0.7, 1, 1.3]),
        "horizon": ("rolling_horizon", [1, 2, 3]),
    }
    base_rate = config["switching_cost"]
    limit = config["time_limit"]
    for seed in config["seeds"]:
        baseline = generate_instance(
            GeneratorConfig(seed=seed, uncertainty=config["uncertainty"])
        )
        nominal = solve_multi_period(
            baseline, switching_cost=base_rate, time_limit=limit
        )
        for factor, (method, values) in factors.items():
            for value in values:
                gen = GeneratorConfig(seed=seed, uncertainty=config["uncertainty"])
                if factor in ("resources", "requests", "periods", "uncertainty"):
                    gen = replace(gen, **{factor: value})
                instance = generate_instance(gen)
                if factor == "capacity_scale":
                    instance = replace(instance, capacity=instance.capacity * value)
                training = sample_scenarios(
                    instance, count=config["training_draws"], seed=10_000 + seed
                )
                evaluation_instance = replace(
                    instance, deviation=config["uncertainty"] * instance.demand
                )
                tests = sample_scenarios(
                    evaluation_instance, count=3, seed=20_000 + seed
                )
                rate = value if factor == "switching_cost" else base_rate
                gamma = (
                    value
                    if factor == "gamma"
                    else min(config["gamma"], instance.demand.shape[0])
                )
                horizon = value if factor == "horizon" else config["horizon"]
                policy = fit_policy(
                    instance,
                    method,
                    training,
                    switching_cost=rate,
                    gamma=gamma,
                    time_limit=limit,
                )
                price = None
                if factor == "gamma" and nominal.status == policy.status == "optimal":
                    nominal_flow = policy.values * baseline.demand
                    performance = flow_metrics(
                        baseline,
                        baseline.demand,
                        nominal_flow,
                        switching_cost=base_rate,
                    )
                    price = nominal.objective - performance["net_value"]
                for sample, demand in enumerate(tests.demand):
                    row, _ = score_policy(
                        instance,
                        policy,
                        demand,
                        switching_cost=rate,
                        horizon=horizon,
                        time_limit=limit,
                    )
                    rows.append(
                        {
                            "factor": factor,
                            "level": value,
                            "seed": seed,
                            "sample": sample,
                            "method": method,
                            "price_of_robustness": price,
                            **row,
                        }
                    )

        for fraction in (0, 0.1, 0.25):
            resources, requests = baseline.compatible.shape
            limits = OperationalLimits(
                (),
                np.full(requests, fraction),
                np.ones(requests),
                baseline.capacity.copy(),
                np.zeros_like(baseline.capacity),
                np.zeros_like(baseline.capacity),
            )
            solution, extra = solve_operational(
                baseline, limits, switching_cost=base_rate, time_limit=limit
            )
            row = {
                "factor": "survival_fraction",
                "level": fraction,
                "seed": seed,
                "sample": 0,
                "method": "operational",
                "fit_status": solution.status,
                "completed": extra is not None,
                "fit_seconds": solution.solve_seconds,
            }
            if extra is not None:
                assert extra.shape[0] == resources
                row.update(
                    flow_metrics(
                        baseline,
                        baseline.demand,
                        solution.allocation,
                        switching_cost=base_rate,
                    )
                )
            rows.append(row)
    return rows


def size_ladder(config: dict) -> pd.DataFrame:
    rows = []
    for seed in config["seeds"]:
        for resources, requests, periods in [(5, 10, 3), (10, 25, 5), (20, 50, 7)]:
            instance = generate_instance(
                GeneratorConfig(resources, requests, periods, seed=seed)
            )
            result = solve_multi_period(
                instance,
                switching_cost=config["switching_cost"],
                time_limit=config["time_limit"],
            )
            rows.append(
                {
                    "seed": seed,
                    "resources": resources,
                    "requests": requests,
                    "periods": periods,
                    "size": resources * requests * periods,
                    "solve_seconds": result.solve_seconds,
                    "status": result.status,
                    "mip_gap": result.mip_gap,
                }
            )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.json"))
    parser.add_argument("--output", type=Path, default=Path("results/benchmark"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(solve_grid(config))
    frame.to_csv(args.output / "sensitivity.csv", index=False)
    ladder = size_ladder(config)
    ladder.to_csv(args.output / "scaling.csv", index=False)
    print(frame.groupby("factor").completed.agg(["sum", "count"]))
    print(ladder.groupby("size").solve_seconds.median())


if __name__ == "__main__":
    main()
