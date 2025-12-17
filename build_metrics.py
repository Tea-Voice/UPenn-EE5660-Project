#!/usr/bin/env python3
"""
Build metrics_by_year.csv from Cit-HepPh.txt and Cit-HepPh-dates.txt

Inputs
------
Cit-HepPh.txt
    Space- or tab-separated pairs "i j" meaning paper i cites paper j.
    Lines starting with '#' are ignored.

Cit-HepPh-dates.txt
    Lines like: "<paper_id><TAB/space><YYYY-MM-DD>" (e.g., "9203201\t1992-02-24")
    Also accepts YYYY-MM or YYYY.

Outputs
-------
metrics_by_year.csv
    year,core_fraction,innovation_index,n_nodes,n_core,n_new,edges_new_total,edges_new_to_periph

coreness.csv (optional with --write-coreness)
    paper_id,year,coreness,indegree

Notes
-----
- Core-periphery is approximated via the maximum k-core in the undirected projection.
- Innovation index counts citations from *new papers in year t* to periphery / all citations by new papers.
  Use --targets-prior-year-only to restrict targets to nodes strictly older than t.
"""

import argparse
import csv
import re
from typing import Dict, Tuple, List, Set

import networkx as nx


# ---------- Date parsing (explicitly supports "id YYYY-MM-DD") ----------

ISO_RE = re.compile(
    r"^(?P<pid>\S+)[\t ]+(?P<y>\d{4})(?:-(?P<m>\d{2})(?:-(?P<d>\d{2}))?)?\s*$"
)

def parse_dates_line(line: str):
    s = line.strip().lstrip("\ufeff")
    if not s or s.startswith("#"):
        return None
    m = ISO_RE.match(s)
    if not m:
        return None
    pid = m.group("pid")
    y = int(m.group("y"))
    mth = int(m.group("m")) if m.group("m") else 1
    # clamp month range
    if mth < 1 or mth > 12:
        mth = 1
    return pid, y, mth

def load_dates(path: str) -> Dict[str, Tuple[int, int]]:
    dates = {}
    bad = 0
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for ln, line in enumerate(f, 1):
            parsed = parse_dates_line(line)
            if parsed is None:
                if line.strip() and not line.lstrip().startswith("#"):
                    bad += 1
                continue
            pid, y, m = parsed
            dates[pid] = (y, m)
    if not dates:
        raise ValueError(
            "No dates parsed. Expect lines like: <paper_id><TAB/space><YYYY-MM-DD>"
        )
    if bad:
        print(f"[WARN] {bad} non-comment lines did not match 'id YYYY-MM-DD' (skipped).")
    # quick peek
    sample = list(dates.items())[:5]
    print("[INFO] Sample parsed dates:", sample)
    return dates


# ---------- Edges ----------

def load_edges(path: str) -> List[Tuple[str, str]]:
    edges = []
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#"):
                continue
            parts = s.split()
            if len(parts) < 2:
                continue
            u, v = parts[0], parts[1]
            if u != v:
                edges.append((u, v))
    if not edges:
        raise ValueError("No edges parsed from Cit-HepPh.txt")
    return edges


# ---------- Utilities ----------

def year_range(dates: Dict[str, Tuple[int, int]], y_min=None, y_max=None):
    ys = [y for (y, m) in dates.values()]
    lo = y_min if y_min is not None else min(ys)
    hi = y_max if y_max is not None else max(ys)
    # If you want to clamp to assignment window, uncomment the next two lines:
    # lo = max(1993, lo)
    # hi = min(2003, hi)
    return range(lo, hi + 1)

def build_snapshot_nodes(dates: Dict[str, Tuple[int, int]], year: int) -> Set[str]:
    return {pid for pid, (y, m) in dates.items() if y <= year}

def build_new_nodes(dates: Dict[str, Tuple[int, int]], year: int) -> Set[str]:
    return {pid for pid, (y, m) in dates.items() if y == year}

def compute_max_kcore_labels(G_dir: nx.DiGraph) -> Dict[str, int]:
    """
    Approximate core-periphery via maximum k-core on the undirected projection.
    Returns dict node -> 1 if in max-k core, else 0 (periphery).
    """
    if G_dir.number_of_nodes() == 0:
        return {}
    G = G_dir.to_undirected(as_view=False)
    if G.number_of_nodes() == 0:
        return {}
    core_num = nx.core_number(G)  # node -> k
    if not core_num:
        return {n: 0 for n in G_dir.nodes()}
    k_max = max(core_num.values())
    labels = {n: 1 if core_num.get(n, 0) == k_max else 0 for n in G_dir.nodes()}
    return labels


# ---------- Main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--edges", default="Cit-HepPh.txt", help="Path to Cit-HepPh.txt")
    ap.add_argument("--dates", default="Cit-HepPh-dates.txt", help="Path to Cit-HepPh-dates.txt")
    ap.add_argument("--out", default="metrics_by_year.csv", help="Output CSV file")
    ap.add_argument("--write-coreness", action="store_true",
                    help="Also write coreness.csv (paper_id,year,coreness,indegree)")
    ap.add_argument("--ymin", type=int, default=1993, help="Earliest year (default 1993)")
    ap.add_argument("--ymax", type=int, default=2003, help="Latest year (default 2003)")
    ap.add_argument("--keep-largest-wcc", action="store_true",
                    help="Keep only largest weakly connected component per snapshot")
    ap.add_argument("--max-nodes", type=int, default=0,
                    help="Optional cap on nodes per snapshot (0 = no cap)")
    ap.add_argument("--targets-prior-year-only", action="store_true",
                    help="When computing innovation, only count targets strictly older than t (y < t)")
    args = ap.parse_args()

    print("[INFO] Loading dates...")
    dates = load_dates(args.dates)
    print(f"[INFO] Parsed {len(dates):,} paper dates")

    print("[INFO] Loading edges...")
    edges = load_edges(args.edges)
    print(f"[INFO] Parsed {len(edges):,} edges")

    years = list(year_range(dates, args.ymin, args.ymax))
    metrics_rows = []
    coreness_rows = []

    for year in years:
        print(f"\n[YEAR {year}] Build snapshot...")
        snapshot_nodes = build_snapshot_nodes(dates, year)
        if not snapshot_nodes:
            print(f"[{year}] No nodes; skip")
            continue

        # Build directed snapshot graph (edges where both ends are in snapshot)
        Gt = nx.DiGraph()
        Gt.add_nodes_from(snapshot_nodes)
        add_e = 0
        for (u, v) in edges:
            if u in snapshot_nodes and v in snapshot_nodes:
                Gt.add_edge(u, v)
                add_e += 1

        print(f"[{year}] Nodes={Gt.number_of_nodes():,} Edges={Gt.number_of_edges():,}")

        if args.keep_largest_wcc and Gt.number_of_nodes() > 0:
            comp = max(nx.weakly_connected_components(Gt), key=len)
            Gt = Gt.subgraph(comp).copy()
            print(f"[{year}] Kept largest WCC: Nodes={Gt.number_of_nodes():,} Edges={Gt.number_of_edges():,}")

        if args.max_nodes > 0 and Gt.number_of_nodes() > args.max_nodes:
            # Keep top-N by in-degree to preserve salient hubs
            indeg = dict(Gt.in_degree())
            keep = set(sorted(Gt.nodes(), key=lambda n: indeg.get(n, 0), reverse=True)[:args.max_nodes])
            Gt = Gt.subgraph(keep).copy()
            print(f"[{year}] Downsampled to top-{args.max_nodes} by indegree.")

        n_nodes = Gt.number_of_nodes()
        if n_nodes == 0:
            print(f"[{year}] Empty after filtering; skip")
            continue

        # ----- Core-periphery via max k-core -----
        labels = compute_max_kcore_labels(Gt)
        n_core = sum(labels.get(n, 0) for n in Gt.nodes())
        core_fraction = n_core / n_nodes if n_nodes > 0 else 0.0

        # ----- Innovation index -----
        new_nodes = build_new_nodes(dates, year) & set(Gt.nodes())
        edges_new_total = 0
        edges_new_to_periph = 0

        if new_nodes:
            # Decide target constraint
            def target_ok(v):
                if not args.targets_prior_year_only:
                    return True
                yv, mv = dates.get(v, (9999, 1))
                return yv < year

            for u, v in Gt.edges():
                if u in new_nodes and target_ok(v):
                    edges_new_total += 1
                    if labels.get(v, 0) == 0:
                        edges_new_to_periph += 1

        innovation_index = (edges_new_to_periph / edges_new_total) if edges_new_total > 0 else 0.0

        # Optional: coreness export (handy for later visualization)
        if args.write_coreness:
            indeg = dict(Gt.in_degree())
            for n in Gt.nodes():
                coreness_rows.append({
                    "paper_id": n,
                    "year": year,
                    "coreness": labels.get(n, 0),
                    "indegree": indeg.get(n, 0)
                })

        print(f"[{year}] n_nodes={n_nodes:,} n_core={n_core:,} "
              f"C_t={core_fraction:.3f} I_t={innovation_index:.3f} "
              f"n_new={len(new_nodes):,} edges_new_total={edges_new_total:,}")

        metrics_rows.append({
            "year": year,
            "core_fraction": f"{core_fraction:.6f}",
            "innovation_index": f"{innovation_index:.6f}",
            "n_nodes": n_nodes,
            "n_core": n_core,
            "n_new": len(new_nodes),
            "edges_new_total": edges_new_total,
            "edges_new_to_periph": edges_new_to_periph
        })

    # ----- Write outputs -----
    with open(args.out, "w", newline="", encoding="utf-8") as f:
        fieldnames = ["year", "core_fraction", "innovation_index",
                      "n_nodes", "n_core", "n_new",
                      "edges_new_total", "edges_new_to_periph"]
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in metrics_rows:
            w.writerow(row)
    print(f"\n[DONE] Wrote {args.out} with {len(metrics_rows)} rows")

    if args.write_coreness and coreness_rows:
        with open("coreness.csv", "w", newline="", encoding="utf-8") as f:
            fieldnames = ["paper_id", "year", "coreness", "indegree"]
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(coreness_rows)
        print("[DONE] Wrote coreness.csv")

    print("\n[TIP] For a truer core–periphery decomposition, you can later swap in a Borgatti–Everett algorithm "
          "(e.g., BCTpy) where we compute max k-core.")

if __name__ == "__main__":
    main()
