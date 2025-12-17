# plot_results_timeseries_and_correlation.py
# Reads metrics_by_year.csv and makes a 2-panel figure:
# (A) time-series of core_fraction and innovation_index (twin axes)
# (B) correlation scatter with regression line and Pearson r

import csv
import numpy as np
import matplotlib.pyplot as plt

def read_metrics_csv(path="metrics_by_year.csv"):
    years, core_frac, innov = [], [], []
    with open(path, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            years.append(int(row["year"]))
            core_frac.append(float(row["core_fraction"]))
            innov.append(float(row["innovation_index"]))
    return np.array(years), np.array(core_frac), np.array(innov)

def pearson_r(x, y):
    x = np.asarray(x); y = np.asarray(y)
    x = x - x.mean(); y = y - y.mean()
    r = (x*y).sum() / np.sqrt((x*x).sum() * (y*y).sum())
    return float(r)

def main():
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    years, C, I = read_metrics_csv("metrics_by_year.csv")

    fig = plt.figure(figsize=(10, 4.2))

    # Panel A: time series with twin y-axes
    ax1 = fig.add_subplot(1, 2, 1)
    l1, = ax1.plot(years, C, linewidth=2, label="Core fraction (Cₜ)")
    ax1.set_xlabel("Year")
    ax1.set_ylabel("Core fraction (Cₜ)")
    ax1.set_xlim(years.min(), years.max())
    ax1.grid(alpha=0.25, linestyle="--")

    ax1b = ax1.twinx()
    l2, = ax1b.plot(years, I, linewidth=2, linestyle="--", label="Innovation index (Iₜ)")
    ax1b.set_ylabel("Innovation index (Iₜ)")

    # Joint legend
    lines = [l1, l2]
    labels = [ln.get_label() for ln in lines]
    ax1.legend(lines, labels, frameon=False, loc="best")
    ax1.set_title("A  Temporal evolution")

    # Optional: annotate transition window
    # ax1.axvspan(1997, 1999, color="gray", alpha=0.15)

    # Panel B: correlation
    ax2 = fig.add_subplot(1, 2, 2)
    ax2.scatter(C, I, s=40, edgecolor="black", linewidth=0.8)
    # regression
    m, b = np.polyfit(C, I, 1)
    xfit = np.linspace(C.min(), C.max(), 100)
    ax2.plot(xfit, m*xfit + b, linewidth=2)

    r = pearson_r(C, I)
    ax2.set_xlabel("Core fraction (Cₜ)")
    ax2.set_ylabel("Innovation index (Iₜ)")
    ax2.grid(alpha=0.25, linestyle="--")
    ax2.set_title(f"B  Correlation (r = {r:.2f})")

    plt.tight_layout()
    plt.savefig("figure2_results.pdf", bbox_inches="tight")
    plt.savefig("figure2_results.png", dpi=300, bbox_inches="tight")

if __name__ == "__main__":
    main()
