#!/usr/bin/env python3
# Plot N(s) vs s on log-log axes for a yearly snapshot, using the SAME Louvain setup
# as in your modularity_time_series_nx.py (undirected simple graph + python-louvain).

import argparse, re, math
from collections import Counter
import matplotlib.pyplot as plt
import networkx as nx
import community as community_louvain  # pip install python-louvain

ISO_RE = re.compile(r"^(?P<pid>\S+)[\t ]+(?P<y>\d{4})(?:-(?P<m>\d{2})(?:-(?P<d>\d{2}))?)?\s*$")

# ---------- I/O (matches your modularity script) ----------
def parse_dates(dates_path):
    dates = {}
    with open(dates_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            m = ISO_RE.match(s)
            if not m:
                continue
            pid = m.group("pid")
            y   = int(m.group("y"))
            mth = int(m.group("m") or 1)
            if mth < 1 or mth > 12:
                mth = 1
            dates[pid] = (y, mth)
    if not dates:
        raise ValueError("No dates parsed; expected '<paper_id> YYYY-MM-DD'.")
    return dates

def parse_edges(edges_path):
    E = []
    with open(edges_path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            a = s.split()
            if len(a) < 2:
                continue
            u, v = a[0], a[1]
            if u != v:
                E.append((u, v))
    if not E:
        raise ValueError("No edges parsed from edges file.")
    return E

def build_snapshot_undirected(nodes_set, edges):
    """Undirected SIMPLE graph (no self/parallel edges), same as your modularity script."""
    G = nx.Graph()
    G.add_nodes_from(nodes_set)
    for u, v in edges:
        if u in nodes_set and v in nodes_set and u != v:
            if not G.has_edge(u, v):
                G.add_edge(u, v)
    return G

# ---------- Community detection (same as your Louvain step) ----------
def louvain_partition(G, seed=7):
    if G.number_of_nodes() == 0 or G.number_of_edges() == 0:
        return {}
    return community_louvain.best_partition(G, random_state=seed)  # node -> community id

# ---------- Optional: log-binning to smooth the tail ----------
def log_binning_from_counts(sizes_sorted, Ns_sorted, num_bins=30):
    # Expand sizes repeated by their counts to bin in log-space
    data = []
    for s, n in zip(sizes_sorted, Ns_sorted):
        data.extend([s] * int(n))
    if not data:
        return [], []
    lo = math.log10(min(data))
    hi = math.log10(max(data))
    if hi <= lo:
        return [], []
    edges = [10 ** (lo + i * (hi - lo) / num_bins) for i in range(num_bins + 1)]
    counts = [0] * num_bins
    for val in data:
        i = min(num_bins - 1, max(0, int((math.log10(val) - lo) / (hi - lo) * num_bins)))
        counts[i] += 1
    centers = [math.sqrt(edges[i] * edges[i + 1]) for i in range(num_bins)]
    return centers, counts

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", default="Cit-HepPh.txt")
    ap.add_argument("--dates", default="Cit-HepPh-dates.txt")
    ap.add_argument("--year", type=int, default=2003, help="Snapshot year (inclusive)")
    ap.add_argument("--keep-largest-comp", dest="keep_largest_comp", action="store_true",
                    help="Keep only the largest connected component before Louvain (matches many modularity runs).")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="figure3_size_frequency_loglog_louvain")
    ap.add_argument("--logbin", action="store_true", help="Overlay log-binned curve for readability.")
    args = ap.parse_args()

    dates = parse_dates(args.dates)
    edges = parse_edges(args.edges)

    # nodes present up to the chosen year
    nodes_t = {pid for pid, (y, m) in dates.items() if y <= args.year}
    G = build_snapshot_undirected(nodes_t, edges)

    if args.keep_largest_comp and G.number_of_nodes() > 0:
        comp = max(nx.connected_components(G), key=len)
        G = G.subgraph(comp).copy()

    print(f"[INFO] Snapshot ≤ {args.year}: n={G.number_of_nodes():,}, m={G.number_of_edges():,}")

    # Louvain partition (same as in your time-series code)
    part = louvain_partition(G, seed=args.seed)
    if not part:
        raise RuntimeError("Graph has no edges; cannot detect communities.")

    # Community sizes
    counts = Counter(part.values())  # comm_id -> size
    sizes = sorted(counts.values(), reverse=True)
    num_comms = len(sizes)
    print(f"[INFO] Louvain communities: k={num_comms:,}, largest={sizes[0]:,}, "
          f"median={sizes[num_comms//2]:,}, smallest={sizes[-1]}")

    # Exact discrete size–frequency N(s)
    size_freq = Counter(sizes)            # key = size s, value = number of communities with that size N(s)
    s_sorted  = sorted(size_freq.keys())  # distinct sizes ascending
    N_sorted  = [size_freq[s] for s in s_sorted]

    # Optional log-binned smoother
    centers, counts_binned = ([], [])
    if args.logbin:
        centers, counts_binned = log_binning_from_counts(s_sorted, N_sorted, num_bins=30)

    # -------- Plot (line–dot on log–log axes) --------
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 12})
    fig, ax = plt.subplots(figsize=(6.4, 4.3))

    ax.plot(s_sorted, N_sorted, marker="o", linestyle="-", linewidth=1.2, markersize=3, label="Exact $N(s)$")

    if args.logbin and centers and counts_binned:
        ax.plot(centers, counts_binned, marker="o", linestyle="-", linewidth=1.2, markersize=3, label="Log-binned $N(s)$")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Community size, $s$")
    ax.set_ylabel(r"Frequency, $N(s)$")
    ax.set_title(f"Community size distribution (HEP–PH {args.year}, Louvain)")
    ax.grid(alpha=0.3, linestyle="--")
    ax.legend(frameon=False, loc="best")

    fig.tight_layout()
    fig.savefig(f"{args.out}.pdf", bbox_inches="tight")
    fig.savefig(f"{args.out}.png", dpi=300, bbox_inches="tight")
    print(f"[DONE] Saved {args.out}.pdf/.png")

if __name__ == "__main__":
    main()
