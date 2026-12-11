from math import ceil
from pathlib import Path

import matplotlib.pyplot as plt

from load_data import NUMERIC_COLUMNS, load_data

RESULTS = Path(__file__).resolve().parent.parent / "results"
FIGURES = RESULTS / "figures"
TABLES = RESULTS / "tables"


def battery_summary(df):
    # compare first and last capacity for each battery
    df = df.sort_values("cycle")
    summary = df.groupby("battery_id").agg(
        observations=("cycle", "size"),
        initial_capacity=("capacity", "first"),
        final_capacity=("capacity", "last"),
    )

    first = summary["initial_capacity"]
    last = summary["final_capacity"]

    # skip batteries with a single row or a zero starting capacity,
    # otherwise the percentage is meaningless (or a divide by zero)
    ok = (summary["observations"] > 1) & (first != 0)
    summary["capacity_loss_pct"] = 100 * (first - last) / first.where(ok)
    return summary


def plot_capacity(df):
    groups = df.sort_values("cycle").groupby("battery_id")
    ncols = 6
    nrows = ceil(groups.ngroups / ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(13, 2 * nrows),
                             sharey=True, squeeze=False, layout="constrained")

    for ax, (bid, g) in zip(axes.flat, groups):
        ax.plot(g["cycle"], g["capacity"], marker=".", markersize=3)
        ax.set_title(bid, fontsize=10)
        ax.grid(alpha=0.25)

    # hide the empty panels at the end
    for ax in list(axes.flat)[groups.ngroups:]:
        ax.set_visible(False)

    fig.suptitle("Capacity by battery and cycle")
    fig.supxlabel("Cycle")
    fig.supylabel("Capacity")
    fig.savefig(FIGURES / "capacity_by_cycle.png", dpi=300)
    plt.close(fig)


def plot_distributions(df):
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), layout="constrained")

    for ax, col, label in zip(axes, ["temperature", "soh"],
                              ["Temperature", "State of health"]):
        ax.hist(df[col], bins=25, color="tab:blue", edgecolor="white")
        ax.set(xlabel=label, ylabel="Count")

    fig.savefig(FIGURES / "temperature_and_soh.png", dpi=300)
    plt.close(fig)


def plot_correlations(corr):
    fig, ax = plt.subplots(figsize=(7, 6), layout="constrained")
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)

    ax.set_xticks(range(len(corr)), corr.columns, rotation=35,
                  ha="right", rotation_mode="anchor")
    ax.set_yticks(range(len(corr)), corr.index)
    ax.set_title("Correlations between variables")

    # write the value in each cell, white text on the dark cells
    for i, row in enumerate(corr.to_numpy()):
        for j, val in enumerate(row):
            color = "white" if abs(val) > 0.65 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center", color=color)

    fig.colorbar(im, ax=ax, label="Pearson r")
    fig.savefig(FIGURES / "correlation_heatmap.png", dpi=300)
    plt.close(fig)


def main():
    df = load_data()
    FIGURES.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    numeric = df[NUMERIC_COLUMNS]
    summary = battery_summary(df)
    corr = numeric.corr(method="pearson")

    numeric.describe().T.to_csv(TABLES / "descriptive_statistics.csv", index_label="variable")
    summary.to_csv(TABLES / "battery_summary.csv")
    corr.to_csv(TABLES / "pearson_correlations.csv", index_label="variable")

    plot_capacity(df)
    plot_distributions(df)
    plot_correlations(corr)

    print(f"{len(df)} rows, {len(summary)} batteries")
    print(f"Saved to {RESULTS}")


if __name__ == "__main__":
    main()