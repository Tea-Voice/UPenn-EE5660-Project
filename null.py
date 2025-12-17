#!/usr/bin/env python3
# Figure 2: Compare real modularity Q to null models (configuration and ER)

import re
import matplotlib.pyplot as plt
import networkx as nx
import community as community_louvain  # pip install python-louvain
import random

# ---------- Config ----------
EDGES_FILE = "Cit-HepPh.txt"
DATES_FILE = "Cit-HepPh-dates.txt"
YEAR_CUTOFF = 2003
OUTPUT = "figure2_modularity_null_models"

ISO_RE = re.compile(r"^(?P<pid>\S+)[\t ]+(?P<y>\d{4})(?:-(?P<m>\d{2})(?:-(?P<d>\d{2}))?)?\s*$")

# ---------- Load ----------
def load_dates(path):
    dates = {}
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"): continue
            m = ISO_RE.match(s)
            if m:
                dates[m.group("pid")] = int(m.group("y"))
    return dates

def load_edges(path):
    E = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"): continue
            a = s.split()
            if len(a) >= 2 and a[0] != a[1]:
                E.append((a[0], a[1]))
    return E

def build_snapshot_undirected(edges, dates, year_cutoff):
    nodes_t = {pid for pid, y in dates.items() if y <= year_cutoff}
    G = nx.Graph()
    G.add_nodes_from(nodes_t)
    for u, v in edges:
        if u in nodes_t and v in nodes_t and u != v:
            if not G.has_edge(u, v):
                G.add_edge(u, v)
    comp = max(nx.connected_components(G), key=len)
    return G.subgraph(comp).copy()

# ---------- Louvain modularity ----------
def louvain_Q(G, seed=7):
    if G.number_of_edges() == 0: return 0.0
    part = community_louvain.best_partition(G, random_state=seed)
    return community_louvain.modularity(part, G)

# ---------- Null models ----------
def config_model_Q(G, seed=19):
    random.seed(seed)
    deg_seq = [d for _, d in G.degree()]
    M = nx.configuration_model(deg_seq, seed=seed)
    M = nx.Graph(M)
    M.remove_edges_from(nx.selfloop_edges(M))
    return louvain_Q(M, seed=seed+100)

def erdos_renyi_Q(G, seed=23):
    n = G.number_of_nodes()
    m = G.number_of_edges()
    p = (2*m)/(n*(n-1))
    H = nx.gnp_random_graph(n, p, seed=seed)
    return louvain_Q(H, seed=seed+200)

# ---------- Main ----------
def main():
    print(f"[INFO] Loading data ≤ {YEAR_CUTOFF}...")
    dates = load_dates(DATES_FILE)
    edges = load_edges(EDGES_FILE)
    G = build_snapshot_undirected(edges, dates, YEAR_CUTOFF)
    print(f"[INFO] Snapshot: n={G.number_of_nodes():,}, m={G.number_of_edges():,}")

    Q_real = louvain_Q(G)
    Q_conf = config_model_Q(G)
    Q_er   = erdos_renyi_Q(G)
    print(f"[INFO] Real Q={Q_real:.4f}, Config Q={Q_conf:.4f}, ER Q={Q_er:.4f}")

    # ---------- Plot ----------
    plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 12})
    labels = ["Real Network", "Config. Model", "Erdős–Rényi"]
    values = [Q_real, Q_conf, Q_er]
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e"]

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(labels, values, color=colors)
    ax.set_ylabel("Modularity $Q$")
    ax.set_title(f"Comparison of Real vs Null Models (HEP–PH {YEAR_CUTOFF})")
    for i, v in enumerate(values):
        ax.text(i, v + 0.01, f"{v:.2f}", ha="center", va="bottom", fontsize=11)
    ax.set_ylim(0, max(values) + 0.1)
    ax.grid(axis="y", alpha=0.3, linestyle="--")

    plt.tight_layout()
    plt.savefig(f"{OUTPUT}.pdf", bbox_inches="tight")
    plt.savefig(f"{OUTPUT}.png", dpi=300, bbox_inches="tight")
    plt.show()

if __name__ == "__main__":
    main()
