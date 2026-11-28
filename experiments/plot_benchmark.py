"""Generate figures from the saved benchmark and sensitivity results."""

import argparse
from pathlib import Path

from resource_allocation.visualization import render_figures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/benchmark"))
    args = parser.parse_args()
    render_figures(args.output)


if __name__ == "__main__":
    main()
