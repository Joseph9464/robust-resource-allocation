"""Evaluate chronological forecasts and their downstream allocation decisions."""

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from resource_allocation.data_generator import GeneratorConfig, generate_instance
from resource_allocation.forecasting.evaluation import (
    calibration_radii,
    forecast_metrics,
    walk_forward,
)
from resource_allocation.forecasting.models import METHODS, fit_forecaster
from resource_allocation.forecasting.planning import evaluate_forecast_policy


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/forecasting.json"))
    parser.add_argument("--output", type=Path, default=Path("results/forecasting"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    train = config["training_periods"]
    test = train + config["calibration_periods"]
    end = test + config["test_periods"]
    rows = []
    for seed in config["seeds"]:
        instance = generate_instance(GeneratorConfig(periods=end, seed=seed))
        terminal = replace(
            instance,
            capacity=instance.capacity[:, test:],
            demand=instance.demand[:, test:],
            deviation=instance.deviation[:, test:],
        )
        for method in METHODS:
            fitted = fit_forecaster(method, instance.demand[:, :train], seed=seed)
            calibration = walk_forward(fitted, instance.demand, train, test)
            radii = calibration_radii(
                calibration,
                instance.demand[:, train:test],
                coverage=config["interval_coverage"],
            )
            forecasts = walk_forward(fitted, instance.demand, test, end)
            errors = forecast_metrics(forecasts, terminal.demand, radii)
            for policy, deviations in (
                ("point", np.zeros_like(radii)),
                ("calibrated_box", radii),
            ):
                outcome = evaluate_forecast_policy(
                    terminal,
                    forecasts,
                    deviations,
                    switching_cost=config["switching_cost"],
                    time_limit=config["time_limit"],
                )
                rows.append(
                    {
                        "seed": seed,
                        "method": method,
                        "policy": policy,
                        **errors,
                        **outcome,
                    }
                )

    args.output.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output / "runs.csv", index=False)
    metrics = [
        "mae",
        "rmse",
        "interval_coverage",
        "mean_interval_width",
        "net_value",
        "satisfaction",
        "total_cost",
    ]
    grouped = frame.groupby(["policy", "method"])
    summary = (
        grouped[metrics].mean().join(grouped.completed.sum().rename("completed_runs"))
    )
    summary.to_csv(args.output / "summary.csv")
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(summary.round(3).to_string())


if __name__ == "__main__":
    main()
