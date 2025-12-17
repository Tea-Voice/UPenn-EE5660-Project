#!/usr/bin/env python3
# modularity_time_series_nx.py
# Temporal modularity (Louvain) on yearly snapshots using networkx + python-louvain.

import argparse, csv, re, random
import networkx as nx
import community as community_louvain  # package name: python-louvain

ISO_RE = re.compile(r"^(?P<pid>\S+)[\t ]+(?P<y>\d{4})(?:-(?P<m>\d{2})(?:-(?P<d>\d{2}))?)?\s*$")

# ------------------ IO ------------------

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
        raise ValueError("No edges parsed from Cit-HepPh.txt")
    return E

# ------------------ Build snapshots ------------------

def build_snapshot_undirected(nodes_set, edges):
    """Undirected SIMPLE graph (no self/parallel edges) for nodes present <= year."""
    G = nx.Graph()
    G.add_nodes_from(nodes_set)
    # add undirected edge if either direction exists
    for u, v in edges:
        if u in nodes_set and v in nodes_set and u != v:
            if not G.has_edge(u, v):
                G.add_edge(u, v)
    return G

# ------------------ Modularity & nulls ------------------

def louvain_Q_k_partition(G, seed=7):
    """Run Louvain and return (Q, k, partition_dict)."""
    if G.number_of_nodes() == 0 or G.number_of_edges() == 0:
        return 0.0, 0, {}
    part = community_louvain.best_partition(G, random_state=seed)
    Q = community_louvain.modularity(part, G)
    k = len(set(part.values()))
    return Q, k, part

def configuration_model_simple(G, seed):
    """Degree-preserving null via configuration model -> simple undirected graph."""
    random.seed(seed)
    deg_seq = [d for _, d in G.degree()]
    if not deg_seq or sum(deg_seq) == 0:
        return nx.Graph()
    M = nx.configuration_model(deg_seq, seed=seed)  # MultiGraph with loops/multiedges
    H = nx.Graph(M)                                 # collapse parallels
    H.remove_edges_from(nx.selfloop_edges(H))       # remove self-loops
    # relabel to 0..n-1 (labels don't matter for modularity)
    mapping = {n: i for i, n in enumerate(H.nodes())}
    H = nx.relabel_nodes(H, mapping, copy=True)
    return H

def null_modularity_stats(G, R=30, base_seed=17):
    """Mean/sd of modularity Q under degree-preserving nulls."""
    import statistics as stats
    if G.number_of_nodes() == 0 or G.number_of_edges() == 0:
        return None, None
    Qs = []
    for r in range(R):
        H = configuration_model_simple(G, seed=base_seed + r)
        if H.number_of_edges() == 0:
            continue
        Qr, _, _ = louvain_Q_k_partition(H, seed=base_seed + 1000 + r)
        Qs.append(Qr)
    if not Qs:
        return None, None
    if len(Qs) == 1:
        return Qs[0], 0.0
    return stats.mean(Qs), stats.stdev(Qs)

# ------------------ Main ------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", default="Cit-HepPh.txt")
    ap.add_argument("--dates", default="Cit-HepPh-dates.txt")
    ap.add_argument("--ymin", type=int, default=1993)
    ap.add_argument("--ymax", type=int, default=2003)
    ap.add_argument("--null-R", type=int, default=30)
    ap.add_argument("--out", default="modularity_by_year.csv")
    ap.add_argument("--keep-largest-comp", dest="keep_largest_comp", action="store_true",
                    help="Keep only the largest connected component per snapshot.")
    ap.add_argument("--max-nodes", type=int, default=0,
                    help="Optionally keep top-N nodes by degree per snapshot (0 = no cap).")
    args = ap.parse_args()

    dates = parse_dates(args.dates)
    edges = parse_edges(args.edges)

    node_year = {pid: y for pid, (y, m) in dates.items()}
    years = range(args.ymin, args.ymax + 1)

    rows = []
    for t in years:
        nodes_t = {pid for pid, y in node_year.items() if y <= t}
        G = build_snapshot_undirected(nodes_t, edges)

        if args.keep_largest_comp and G.number_of_nodes() > 0:
            comp = max(nx.connected_components(G), key=len)
            G = G.subgraph(comp).copy()

        if args.max_nodes and G.number_of_nodes() > args.max_nodes:
            deg = dict(G.degree())
            keep = set(sorted(G.nodes(), key=lambda n: deg.get(n, 0), reverse=True)[:args.max_nodes])
            G = G.subgraph(keep).copy()

        Q, k, part = louvain_Q_k_partition(G, seed=7)

        mu = sd = z = ""
        if args.null_R > 0 and G.number_of_edges() > 0:
            mu_val, sd_val = null_modularity_stats(G, R=args.null_R, base_seed=17)
            if mu_val is not None:
                mu = f"{mu_val:.6f}"
                sd = f"{sd_val:.6f}"
                if sd_val and sd_val > 0:
                    z = f"{(Q - float(mu)) / float(sd):.3f}"

        print(f"[{t}] n={G.number_of_nodes():,} m={G.number_of_edges():,}  Q={Q:.4f}  k={k}  z={z}")

        rows.append({
            "year": t,
            "Q": f"{Q:.6f}",
            "k": k,
            "null_mean": mu,
            "null_sd": sd,
            "z": z,
            "n_nodes": G.number_of_nodes(),
            "n_edges": G.number_of_edges(),
        })

    with open(args.out, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["year","Q","k","null_mean","null_sd","z","n_nodes","n_edges"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader(); w.writerows(rows)
    print(f"[DONE] Wrote {args.out}")

if __name__ == "__main__":
    main()
