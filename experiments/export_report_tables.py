"""Export LaTeX rows from the saved experiment summaries."""

import csv
from pathlib import Path


def write_table(path: Path, headings: str, rows: list[str]) -> None:
    lines = [
        r"\begin{tabular}{lrrrrr}",
        r"\toprule",
        headings + r" \\",
        r"\midrule",
        *rows,
        r"\bottomrule",
        r"\end{tabular}",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    tables = root / "docs" / "tables"
    tables.mkdir(exist_ok=True)
    with (root / "results/benchmark/summary.csv").open(newline="") as source:
        rows = [
            f"{r['method'].replace('_', ' ').title()} & "
            f"{float(r['mean_value']):.2f} & {float(r['lowest_value']):.2f} & "
            f"{float(r['std_value']):.2f} & {100 * float(r['mean_satisfaction']):.2f} & "
            f"{100 * float(r['mean_violation']):.2f} \\\\"
            for r in csv.DictReader(source)
        ]
    write_table(
        tables / "benchmark.tex",
        r"Policy & Mean & Minimum & SD & Served (\%) & Violations (\%)",
        rows,
    )

    with (root / "results/forecasting/summary.csv").open(newline="") as source:
        forecasts = list(csv.DictReader(source))
    points = {r["method"]: r for r in forecasts if r["policy"] == "point"}
    rows = []
    for box in forecasts:
        if box["policy"] != "calibrated_box":
            continue
        point = points[box["method"]]
        rows.append(
            f"{box['method'].replace('_', ' ').title()} & {float(box['mae']):.3f} & "
            f"{float(box['rmse']):.3f} & {100 * float(box['interval_coverage']):.1f} & "
            f"{float(point['net_value']):.2f} & {float(box['net_value']):.2f} \\\\"
        )
    write_table(
        tables / "forecasting.tex",
        r"Forecaster & MAE & RMSE & Coverage (\%) & Point value & Box value",
        rows,
    )


if __name__ == "__main__":
    main()
