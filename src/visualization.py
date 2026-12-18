"""Consistent static figures for EDA and baseline evaluation."""
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.common import CLASSES, Run

COLORS = ["#087E83", "#EF9C38", "#B74864"]
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.axisbelow": True, "pdf.fonttype": 42})


def save(fig: plt.Figure, stem: Path) -> None:
    """Export a publication-resolution raster and a vector PDF."""
    fig.savefig(stem.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(stem.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def bars(values: pd.Series, title: str, label: str, stem: Path, horizontal: bool = False) -> None:
    """Render a bar chart preserving the supplied category order."""
    if horizontal:
        values = values.rename(index=lambda label: fill(str(label), width=42))
        lines = sum(label.count("\n") + 1 for label in values.index)
        fig, ax = plt.subplots(figsize=(9, max(3.4, lines * .26)), layout="constrained")
        values.plot.barh(ax=ax, color=COLORS[0])
    else:
        fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
        values.plot.bar(ax=ax, color=COLORS[0], rot=30)
    ax.set(title=title, xlabel=label if horizontal else "", ylabel="" if horizontal else label)
    ax.grid(axis="x" if horizontal else "y", alpha=.2)
    save(fig, stem)


def heatmap(values: pd.DataFrame, title: str, stem: Path, lo: float, hi: float,
            cmap: str = "Blues", annotate: bool = False, percent: bool = False,
            xlabel: str = "", ylabel: str = "") -> None:
    """Draw a labeled matrix with a fixed color range."""
    width = max(5, min(19, len(values.columns) * .45 + 3))
    height = max(4, min(17, len(values.index) * .42 + 2))
    fig, ax = plt.subplots(figsize=(width, height), layout="constrained")
    image = ax.imshow(values, vmin=lo, vmax=hi, cmap=cmap, aspect="auto")
    ax.set(title=title, xlabel=xlabel, ylabel=ylabel, xticks=range(len(values.columns)), yticks=range(len(values.index)))
    ax.set_xticklabels(values.columns, rotation=60, ha="right")
    ax.set_yticklabels(values.index)
    fig.colorbar(image, ax=ax, shrink=.8)
    if annotate:
        for (row, col), value in np.ndenumerate(values.to_numpy()):
            label = f"{value:.1%}" if percent else f"{value:g}"
            ax.text(col, row, label, va="center", ha="center",
                    color="white" if value > hi * .58 else "#13233A")
    save(fig, stem)


def missing_heatmap(flags: pd.DataFrame, stem: Path) -> None:
    """Show the density of missing values for all records in source order."""
    fig, ax = plt.subplots(figsize=(12, 5), layout="constrained")
    ax.imshow(flags, aspect="auto", cmap="Blues", interpolation="nearest", vmin=0, vmax=1)
    ax.set(title="Missing values and placeholders by source row", ylabel="Source row index",
           xticks=range(len(flags.columns)))
    ax.set_xticklabels(flags.columns, rotation=65, ha="right")
    save(fig, stem)


def severity_by_category(values: pd.DataFrame, title: str, stem: Path) -> None:
    """Plot within-category severity proportions and label sample counts."""
    values = values.reindex(columns=CLASSES, fill_value=0)
    totals = values.sum(axis=1)
    fractions = values.div(totals, axis=0)
    fractions.index = [f"{name} (n={count:,})" for name, count in totals.items()]
    fig, ax = plt.subplots(figsize=(9.5, max(4, .4 * len(fractions))), layout="constrained")
    fractions.plot.barh(stacked=True, color=COLORS, ax=ax)
    ax.set(title=title, xlabel="Proportion within category", ylabel="", xlim=(0, 1))
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.16), ncol=3, frameon=False)
    save(fig, stem)


def compare(values: pd.DataFrame, column: str, label: str, run: Run) -> None:
    """Display a validation or timing comparison across experimental settings."""
    table = values.pivot(index="id", columns="experiment", values=column).sort_index()
    table = table.reindex(columns=[name for name in ("standard", "class_weighted") if name in table])
    fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
    table.plot.bar(ax=ax, color=COLORS[:len(table.columns)], rot=0)
    ax.set(title=label, xlabel="Model ID", ylabel=label)
    ax.grid(axis="y", alpha=.2)
    ax.legend(title="Experiment", frameon=False)
    save(fig, run.path(f"results/figures/baselines/comparison_{column}"))

