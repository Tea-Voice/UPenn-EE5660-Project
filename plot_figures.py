from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_metrics(core_path: Path, innovation_path: Path) -> pd.DataFrame:
    core_df = pd.read_csv(core_path, usecols=["year", "core_fraction"])
    innovation_df = pd.read_csv(innovation_path, usecols=["year", "innovation_index"])
    merged = pd.merge(core_df, innovation_df, on="year", how="inner")
    merged = merged.dropna(subset=["core_fraction", "innovation_index"])
    merged = merged.sort_values("year")
    return merged


def compute_regression(data: pd.DataFrame) -> Tuple[np.ndarray, float]:
    x = data["core_fraction"].values
    y = data["innovation_index"].values
    slope, intercept = np.polyfit(x, y, 1)
    corr = data[["core_fraction", "innovation_index"]].corr(method="pearson").iloc[0, 1]
    return np.array([slope, intercept]), corr


def plot_time_series(data: pd.DataFrame) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(
        data["year"],
        data["core_fraction"],
        color="tab:red",
        marker="o",
        label="Core Fraction $C_t$",
    )
    ax.set_xlabel("Year")
    ax.set_ylabel("Core Fraction $C_t$", color="tab:red")
    ax.tick_params(axis="y", labelcolor="tab:red")
    ax.set_xticks(data["year"])
    ax.set_title("Temporal Evolution of Core Fraction and Innovation Index")

    twin = ax.twinx()
    twin.plot(
        data["year"],
        data["innovation_index"],
        color="tab:blue",
        marker="s",
        linestyle="--",
        label="Innovation Index $I_t$",
    )
    twin.set_ylabel("Innovation Index $I_t$", color="tab:blue")
    twin.tick_params(axis="y", labelcolor="tab:blue")

    transition_years = (1997, 1999)
    ax.axvspan(
        transition_years[0],
        transition_years[1],
        color="grey",
        alpha=0.1,
        label="Transition (1997–1999)",
    )

    lines, labels = ax.get_legend_handles_labels()
    twin_lines, twin_labels = twin.get_legend_handles_labels()
    ax.legend(lines + twin_lines, labels + twin_labels, loc="upper left")
    return fig


def plot_correlation(data: pd.DataFrame, regression: np.ndarray, corr: float) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.scatter(
        data["core_fraction"],
        data["innovation_index"],
        color="tab:purple",
        edgecolor="white",
        linewidth=0.75,
    )
    slope, intercept = regression
    x_vals = np.linspace(data["core_fraction"].min(), data["core_fraction"].max(), 100)
    y_vals = slope * x_vals + intercept
    ax.plot(x_vals, y_vals, color="tab:gray", linestyle="-", label="Linear fit")
    ax.set_xlabel("Core Fraction $C_t$")
    ax.set_ylabel("Innovation Index $I_t$")
    ax.set_title("Correlation Between Core Fraction and Innovation Index")
    for _, row in data.iterrows():
        ax.annotate(
            int(row["year"]),
            (row["core_fraction"], row["innovation_index"]),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=8,
        )
    ax.legend(loc="upper right")
    ax.text(
        0.04,
        0.96,
        f"$r = {corr:.2f}$",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=11,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8),
    )
    return fig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate Figure 2 panels from precomputed metrics.")
    parser.add_argument(
        "--core",
        type=Path,
        default=Path("outputs/core_metrics.csv"),
        help="Path to core metrics CSV.",
    )
    parser.add_argument(
        "--innovation",
        type=Path,
        default=Path("outputs/innovation_metrics.csv"),
        help="Path to innovation metrics CSV.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory to save the generated figures.",
    )
    parser.add_argument(
        "--time-filename",
        type=str,
        default="figure2a_time_series.png",
        help="Filename for the time-series figure.",
    )
    parser.add_argument(
        "--correlation-filename",
        type=str,
        default="figure2b_correlation.png",
        help="Filename for the correlation figure.",
    )
    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Output DPI for the saved figure.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data = load_metrics(args.core, args.innovation)
    if data.empty:
        raise ValueError("Merged dataset is empty; ensure metrics CSV files contain overlapping years.")

    regression, corr = compute_regression(data)

    plt.style.use("seaborn-v0_8-whitegrid")
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    time_series_fig = plot_time_series(data)
    time_series_path = output_dir / args.time_filename
    time_series_fig.savefig(time_series_path, dpi=args.dpi)
    plt.close(time_series_fig)

    correlation_fig = plot_correlation(data, regression, corr)
    correlation_path = output_dir / args.correlation_filename
    correlation_fig.savefig(correlation_path, dpi=args.dpi)
    plt.close(correlation_fig)


if __name__ == "__main__":
    main()
