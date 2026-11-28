"""Run paired held-out benchmarks and write machine-readable results."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from resource_allocation.data_generator import GeneratorConfig, generate_instance
from resource_allocation.evaluation.benchmark import METHODS, fit_policy, score_policy
from resource_allocation.models.stochastic import sample_scenarios


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/benchmark.json"))
    parser.add_argument("--output", type=Path, default=Path("results/benchmark"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in config["seeds"]:
        instance = generate_instance(
            GeneratorConfig(seed=seed, uncertainty=config["uncertainty"])
        )
        training = sample_scenarios(
            instance, count=config["training_draws"], seed=10_000 + seed
        )
        held_out = sample_scenarios(
            instance, count=config["test_draws"], seed=20_000 + seed
        )
        trajectories = [*held_out.demand, instance.demand + instance.deviation]
        options = {key: config[key] for key in ("switching_cost", "time_limit")}
        for method in METHODS:
            policy = fit_policy(
                instance, method, training, gamma=config["gamma"], **options
            )
            for sample, demand in enumerate(trajectories):
                row, flow = score_policy(
                    instance, policy, demand, horizon=config["horizon"], **options
                )
                cohort = "held_out" if sample < len(held_out.demand) else "upper_corner"
                rows.append(
                    {
                        "seed": seed,
                        "method": method,
                        "sample": sample,
                        "cohort": cohort,
                        **row,
                    }
                )
                if (
                    method == "deterministic"
                    and seed == config["seeds"][0]
                    and sample == 0
                    and flow is not None
                ):
                    np.savez_compressed(
                        args.output / "example.npz",
                        flow=flow,
                        demand=demand,
                        capacity=instance.capacity,
                    )
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output / "trajectories.csv", index=False)
    held = frame[frame.cohort == "held_out"]
    fit_times = (
        held.drop_duplicates(["method", "seed"]).groupby("method").fit_seconds.mean()
    )
    summary = held.groupby("method").agg(
        attempted=("completed", "size"),
        completed=("completed", "sum"),
        mean_value=("net_value", "mean"),
        lowest_value=("net_value", "min"),
        std_value=("net_value", "std"),
        mean_total_cost=("total_cost", "mean"),
        mean_satisfaction=("satisfaction", "mean"),
        mean_violation=("raw_capacity_violation_rate", "mean"),
        mean_switching_cost=("switching_cost", "mean"),
        mean_changed_links=("changed_links", "mean"),
        mean_survival=("surviving_demand_fraction", "mean"),
        mean_mip_gap=("mip_gap", "mean"),
        mean_dispatch_seconds=("dispatch_seconds", "mean"),
    )
    summary["mean_fit_seconds"] = fit_times
    summary.to_csv(args.output / "summary.csv")
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(
        summary[
            ["completed", "mean_value", "mean_satisfaction", "mean_violation"]
        ].round(4)
    )


if __name__ == "__main__":
    main()
