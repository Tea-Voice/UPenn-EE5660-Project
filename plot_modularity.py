# plot_modularity_timeseries.py
# Plots modularity Q_t (primary y) and community count k_t (secondary y)

import csv
import numpy as np
import matplotlib.pyplot as plt

def read_csv(path="modularity_by_year.csv"):
    year, Q, k = [], [], []
    with open(path, "r", encoding="utf-8") as f:
        for i, row in enumerate(csv.DictReader(f), start=1):
            try:
                year.append(int(row["year"]))
                Q.append(float(row["Q"]))
                k.append(int(row["k"]))
            except Exception:
                # skip malformed rows silently
                continue
    return np.array(year), np.array(Q, float), np.array(k, int)

def main():
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})
    years, Q, K = read_csv()

    fig = plt.figure(figsize=(9, 6))
    ax = fig.add_subplot(1, 1, 1)

    l1, = ax.plot(years, Q, linewidth=1, label="Modularity $Q_t$", color='blue')
    ax.set_xlabel("Year")
    ax.set_ylabel("Modularity $Q_t$")
    ax.grid(alpha=0.25, linestyle="--")
    ax.set_xlim(years.min(), years.max())

    ax2 = ax.twinx()
    l2, = ax2.plot(years, K, linewidth=1, linestyle="--", label="Communities $k_t$", color='red')
    ax2.set_ylabel("Communities $k_t$")

    lines = [l1, l2]
    labels = [ln.get_label() for ln in lines]
    ax.legend(lines, labels, frameon=False, loc="upper left")
    ax.set_title("Temporal evolution of modularity and community count")

    plt.tight_layout()
    plt.savefig("figureA_modularity_timeseries.pdf", bbox_inches="tight")
    plt.savefig("figureA_modularity_timeseries.png", dpi=300, bbox_inches="tight")

if __name__ == "__main__":
    main()
