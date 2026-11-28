"""Render the benchmark figures from saved numerical outputs."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd

COLOR = "#136a70"


def render_figures(results: Path) -> None:
    """Export twelve PNG figures and vector copies of the aggregate plots."""
    target = results / "figures"
    target.mkdir(exist_ok=True)
    benchmark = pd.read_csv(results / "trajectories.csv")
    held = benchmark[(benchmark.cohort == "held_out") & benchmark.completed]
    summary = pd.read_csv(results / "summary.csv").set_index("method")
    sensitivity = pd.read_csv(results / "sensitivity.csv")
    scaling = pd.read_csv(results / "scaling.csv")
    with np.load(results / "example.npz") as example:
        flow, demand, capacity = (
            example[key] for key in ("flow", "demand", "capacity")
        )
    periods = np.arange(1, flow.shape[-1] + 1)
    plt.rcParams.update(
        {
            "axes.grid": True,
            "grid.alpha": 0.22,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "font.size": 10,
        }
    )

    def start(title, xlabel="", ylabel=""):
        fig, ax = plt.subplots(figsize=(8, 4.5), layout="constrained")
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        return fig, ax

    def export(fig, name, *, vector=True):
        fig.savefig(target / f"{name}.png", dpi=300)
        if vector:
            fig.savefig(target / f"{name}.pdf")
        plt.close(fig)

    fig, ax = start("Bipartite allocation · representative period 1")
    graph = nx.Graph()
    left = [f"R{i + 1}" for i in range(flow.shape[0])]
    right = [f"D{j + 1}" for j in range(flow.shape[1])]
    graph.add_nodes_from(left, bipartite=0)
    graph.add_nodes_from(right, bipartite=1)
    for i, j in zip(*np.nonzero(flow[:, :, 0] > 1e-7), strict=True):
        graph.add_edge(left[i], right[j], weight=float(flow[i, j, 0]))
    nx.draw_networkx(
        graph,
        nx.bipartite_layout(graph, left),
        ax=ax,
        node_color=["#a5d9d9"] * len(left) + ["#e5edf1"] * len(right),
        font_size=8,
        width=[0.45 + 0.25 * data["weight"] for _, _, data in graph.edges(data=True)],
        edge_color=COLOR,
    )
    export(fig, "01_bipartite", vector=False)

    fig, ax = start(
        "Allocation by resource and request · period 1", "Request", "Resource"
    )
    heatmap = ax.imshow(flow[:, :, 0], cmap="viridis", aspect="auto")
    ax.grid(False)
    ax.set_xticks(range(len(right)), right)
    ax.set_yticks(range(len(left)), left)
    fig.colorbar(heatmap, ax=ax, label="Allocated units")
    export(fig, "02_heatmap", vector=False)

    fig, ax = start(
        "Realized demand and delivered service", "Period", "Quantity (units)"
    )
    ax.plot(periods, demand.sum(axis=0), "o-", label="Demand", color="#1a355b")
    ax.plot(periods, flow.sum(axis=(0, 1)), "o-", label="Service", color=COLOR)
    ax.set_xticks(periods)
    ax.legend()
    export(fig, "03_demand")

    fig, ax = start("Resource utilization", "Period", "Capacity used (%)")
    usage = np.divide(
        flow.sum(axis=1), capacity, out=np.zeros_like(capacity), where=capacity > 0
    )
    ax.plot(periods, 100 * usage.T, marker="o")
    ax.set_xticks(periods)
    ax.legend(left, ncols=min(5, len(left)))
    export(fig, "04_utilization")

    fig, ax = start(
        "Mean held-out net value", "Net value (synthetic currency)", "Policy"
    )
    ax.barh(summary.index, summary.mean_value, color=COLOR)
    export(fig, "05_objective")

    fig, ax = start(
        "Policy fit and per-trajectory dispatch times", "Mean wall time (s)", "Policy"
    )
    ax.barh(summary.index, summary.mean_fit_seconds, label="Fit", color="#1a355b")
    ax.barh(
        summary.index,
        summary.mean_dispatch_seconds,
        left=summary.mean_fit_seconds,
        label="Dispatch",
        color=COLOR,
    )
    ax.legend()
    export(fig, "06_runtime")

    fig, ax = start(
        "Box plan sensitivity to assumed uncertainty",
        "Training deviation / nominal demand",
        "Mean held-out demand served (%)",
    )
    uncertainty = (
        sensitivity[sensitivity.factor == "uncertainty"]
        .groupby("level")
        .satisfaction.mean()
    )
    ax.plot(uncertainty.index, 100 * uncertainty, "o-", color=COLOR)
    export(fig, "07_uncertainty")

    fig, ax = start(
        "Price of robustness under nominal scoring",
        "Uncertainty budget Γ",
        "Mean nominal opportunity cost (synthetic currency)",
    )
    price = (
        sensitivity[sensitivity.factor == "gamma"]
        .groupby("level")
        .price_of_robustness.mean()
    )
    ax.plot(price.index, price, "o-", color=COLOR)
    export(fig, "08_price_of_robustness")

    fig, ax = start(
        "Allocation changes by transition · representative trajectory",
        "Destination period",
        "Links with changed flow",
    )
    switches = np.count_nonzero(np.abs(np.diff(flow, axis=2)) > 1e-7, axis=(0, 1))
    ax.bar(periods[1:], switches, color=COLOR)
    ax.set_xticks(periods[1:])
    export(fig, "09_switching")

    fig, ax = start(
        "Deterministic joint model scaling",
        "Dense edge-period count (I × J × T)",
        "Solve time (s)",
    )
    medians = scaling.groupby("size").solve_seconds.median()
    ax.scatter(
        scaling["size"],
        scaling.solve_seconds,
        alpha=0.45,
        color="#1a355b",
        label="Runs",
    )
    ax.plot(medians.index, medians, "o-", color=COLOR, label="Median")
    ax.set(xscale="log", yscale="log")
    ax.legend()
    export(fig, "10_scaling")

    fig, ax = start(
        "Distribution of held-out net value", "Policy", "Net value (synthetic currency)"
    )
    names = list(summary.index)
    ax.boxplot(
        [held[held.method == name].net_value for name in names],
        orientation="horizontal",
        tick_labels=names,
    )
    ax.set(xlabel="Net value (synthetic currency)", ylabel="Policy")
    export(fig, "11_score_distribution")

    fig, ax = start(
        "Observed cost–service trade-off",
        "Mean total cost (synthetic currency)",
        "Mean demand served (%)",
    )
    for name, row in summary.iterrows():
        ax.scatter(row.mean_total_cost, 100 * row.mean_satisfaction, label=name)
    ax.legend(fontsize=8, ncols=2)
    export(fig, "12_cost_service")
