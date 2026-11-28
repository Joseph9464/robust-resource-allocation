"""Inspect synthetic instances from the command line."""

import argparse
import json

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
    args = parser.parse_args()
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
    print(
        json.dumps(
            {
                "instance": args.instance,
                "seed": config.seed,
                "uncertainty": config.uncertainty,
                "resources": config.resources,
                "requests": config.requests,
                "periods": config.periods,
                "capacity_per_period": instance.capacity.sum(axis=0).tolist(),
                "demand_per_period": instance.demand.sum(axis=0).tolist(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
