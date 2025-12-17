import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ============================================================
# 1. Load HepPh citation network
# ============================================================

edge_file = "Cit-HepPh.txt"
date_file = "cit-HepPh-dates.txt"

edges = []
with open(edge_file, "r") as f:
    for line in f:
        if line.startswith("#") or len(line.strip()) == 0:
            continue
        u, v = line.strip().split()
        edges.append((u, v))

G = nx.DiGraph()
G.add_edges_from(edges)
print(f"Graph loaded: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")


# ============================================================
# 2. Compute centrality measures
# ============================================================

# Raw degrees (not normalized)
in_deg_raw = dict(G.in_degree())
out_deg_raw = dict(G.out_degree())

# Betweenness centrality (approximate for speed)
bet_cent = nx.betweenness_centrality(G, k=2000, normalized=True, seed=42)

# Convert to arrays
degree_vals = np.array(list(in_deg_raw.values()))
bet_vals = np.array(list(bet_cent.values()))


# ============================================================
# 3. Create log-spaced bins (10 bins per decade)
# ============================================================

def make_log_bins(data, bins_per_decade=10):
    data = np.array(data)
    data = data[data > 0]   # remove zeros for log space
    min_nonzero = data.min()
    max_val = data.max()
    decades = np.log10(max_val) - np.log10(min_nonzero)
    total_bins = int(bins_per_decade * decades)
    log_bins = np.logspace(np.log10(min_nonzero), np.log10(max_val), total_bins)
    return log_bins

degree_bins = make_log_bins(degree_vals, bins_per_decade=10)
bet_bins = make_log_bins(bet_vals[bet_vals > 0], bins_per_decade=10)


# ============================================================
# 4. Plot Degree Distribution (10 bins/decade)
# ============================================================

plt.figure(figsize=(10, 6))
plt.hist(degree_vals[degree_vals > 0],
         bins=degree_bins,
         color="steelblue",
         alpha=0.9)

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Number of Citations (In-Degree $k_{in}$)", fontsize=12)
plt.ylabel("Frequency (Exact Count)", fontsize=12)
plt.title("Degree Distribution (Counts, 10 bins/decade)", fontsize=14)

plt.grid(True, which="both", ls="--", alpha=0.3)
plt.tight_layout()
plt.show()


# ============================================================
# 5. Plot Betweenness Centrality Distribution (10 bins/decade)
# ============================================================

plt.figure(figsize=(10, 6))
plt.hist(bet_vals[bet_vals > 0],
         bins=bet_bins,
         color="darkorange",
         alpha=0.9)

plt.xscale("log")
plt.yscale("log")

plt.xlabel("Betweenness Centrality $C_B$", fontsize=12)
plt.ylabel("Frequency (Exact Count)", fontsize=12)
plt.title("Betweenness Centrality Distribution (10 bins/decade)", fontsize=14)

plt.grid(True, which="both", ls="--", alpha=0.3)
plt.tight_layout()
plt.show()
