#!/usr/bin/env python3
"""
Compute structural controllability on yearly snapshots of the citation network.

For each year t, we build the cumulative directed graph G_t (all papers with
year <= t) and compute the minimum set of driver nodes under the structural
controllability framework (Liu et al., Nature 2011). Driver nodes correspond to
unmatched nodes on the "in" side of a maximum bipartite matching built from
directed edges.

Outputs
-------
- CSV with summary statistics per year
- Optional JSON with the list of driver nodes per year (useful for downstream
  visualizations)
"""

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, Iterable, List, Set, Tuple

import networkx as nx

from build_metrics import (
    build_snapshot_nodes,
    load_dates,
    load_edges,
    year_range,
)


# --------------------------------------------------------------------------- #
# Core controllability routine                                               #
# --------------------------------------------------------------------------- #
def _build_bipartite_for_matching(G: nx.DiGraph) -> Tuple[nx.Graph, Set[str], Set[str]]:
    """
    Build a bipartite representation of a directed graph.

    Left partition: ("out", u) for every node u
    Right partition: ("in", v) for every node v
    Edges: ("out", u) -- ("in", v) for each directed edge u -> v
    """
    left = {("out", n) for n in G.nodes()}
    right = {("in", n) for n in G.nodes()}
    B = nx.Graph()
    B.add_nodes_from(left, bipartite=0)
    B.add_nodes_from(right, bipartite=1)
    for u, v in G.edges():
        B.add_edge(("out", u), ("in", v))
    return B, left, right


def structural_controllability(G: nx.DiGraph) -> Dict[str, object]:
    """
    Compute driver nodes via maximum bipartite matching.

    Returns a dictionary with:
      - driver_nodes: set of node ids that must be directly controlled
      - driver_fraction: |driver_nodes| / |V|
      - matching_size: size of the maximum matching (edges)
      - unmatched_in: count of unmatched nodes on the "in" side
    """
    n = G.number_of_nodes()
    m = G.number_of_edges()
    if n == 0:
        return {
            "driver_nodes": set(),
            "driver_fraction": 0.0,
            "matching_size": 0,
            "unmatched_in": 0,
            "node_count": 0,
            "edge_count": 0,
        }

    B, left, right = _build_bipartite_for_matching(G)
    if B.number_of_edges() == 0:
        driver_nodes = set(G.nodes())
        return {
            "driver_nodes": driver_nodes,
            "driver_fraction": 1.0,
            "matching_size": 0,
            "unmatched_in": len(driver_nodes),
            "node_count": n,
            "edge_count": m,
        }

    matching = nx.algorithms.bipartite.maximum_matching(B, top_nodes=left)
    # Nodes on the "in" side that are unmatched are the driver nodes.
    unmatched_right = {node for node in right if node not in matching}
    driver_nodes = {node_id for (_, node_id) in unmatched_right}

    # Ensure at least one driver node (controllability requires a control signal).
    if not driver_nodes:
        min_node = min(G.nodes(), key=lambda x: G.in_degree(x))
        driver_nodes = {min_node}

    matching_size = int(len(matching) / 2)  # matching dict stores both endpoints
    return {
        "driver_nodes": driver_nodes,
        "driver_fraction": len(driver_nodes) / n if n else 0.0,
        "matching_size": matching_size,
        "unmatched_in": len(unmatched_right),
        "node_count": n,
        "edge_count": m,
    }


# --------------------------------------------------------------------------- #
# Snapshot building helpers                                                  #
# --------------------------------------------------------------------------- #
def build_snapshot_graph(
    edges: Iterable[Tuple[str, str]],
    allowed_nodes: Set[str],
) -> nx.DiGraph:
    """Return the directed subgraph induced by allowed_nodes."""
    G = nx.DiGraph()
    G.add_nodes_from(allowed_nodes)
    for u, v in edges:
        if u in allowed_nodes and v in allowed_nodes and u != v:
            G.add_edge(u, v)
    return G


def maybe_keep_largest_wcc(G: nx.DiGraph, enabled: bool) -> nx.DiGraph:
    if not enabled or G.number_of_nodes() == 0:
        return G
    comp = max(nx.weakly_connected_components(G), key=len)
    return G.subgraph(comp).copy()


def maybe_downsample_by_indegree(G: nx.DiGraph, max_nodes: int) -> nx.DiGraph:
    if max_nodes <= 0 or G.number_of_nodes() <= max_nodes:
        return G
    indeg = dict(G.in_degree())
    keep = set(sorted(G.nodes(), key=lambda n: indeg.get(n, 0), reverse=True)[:max_nodes])
    return G.subgraph(keep).copy()


# --------------------------------------------------------------------------- #
# CLI                                                                         #
# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Structural controllability on yearly snapshots (Liu et al. 2011)."
    )
    ap.add_argument("--edges", default="Cit-HepPh.txt", help="Path to Cit-HepPh.txt")
    ap.add_argument("--dates", default="cit-HepPh-dates.txt", help="Path to cit-HepPh-dates.txt")
    ap.add_argument("--ymin", type=int, default=1993, help="Earliest year (default 1993)")
    ap.add_argument("--ymax", type=int, default=2003, help="Latest year (default 2003)")
    ap.add_argument(
        "--out",
        type=Path,
        default=Path("outputs") / "controllability_by_year.csv",
        help="Output CSV path (default outputs/controllability_by_year.csv)",
    )
    ap.add_argument(
        "--drivers-json",
        type=Path,
        default=Path("outputs") / "driver_nodes_by_year.json",
        help="Optional JSON with driver node lists per year",
    )
    ap.add_argument(
        "--keep-largest-wcc",
        action="store_true",
        help="Keep only the largest weakly connected component per snapshot",
    )
    ap.add_argument(
        "--max-nodes",
        type=int,
        default=0,
        help="Optional cap on nodes per snapshot (keep top-N by indegree; 0 = no cap)",
    )
    return ap.parse_args()


def main() -> None:
    args = parse_args()

    print("[INFO] Loading dates...")
    dates = load_dates(str(args.dates))
    print(f"[INFO] Parsed {len(dates):,} paper dates")

    print("[INFO] Loading edges...")
    edges = load_edges(str(args.edges))
    print(f"[INFO] Parsed {len(edges):,} edges")

    years = list(year_range(dates, args.ymin, args.ymax))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.drivers_json:
        args.drivers_json.parent.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    drivers_by_year: Dict[str, List[str]] = {}

    for year in years:
        print(f"\n[YEAR {year}] Build snapshot...")
        snapshot_nodes = build_snapshot_nodes(dates, year)
        if not snapshot_nodes:
            print(f"[{year}] No nodes; skip")
            continue

        Gt = build_snapshot_graph(edges, snapshot_nodes)
        if args.keep_largest_wcc:
            Gt = maybe_keep_largest_wcc(Gt, True)
        Gt = maybe_downsample_by_indegree(Gt, args.max_nodes)

        print(f"[{year}] Nodes={Gt.number_of_nodes():,} Edges={Gt.number_of_edges():,}")
        metrics = structural_controllability(Gt)
        driver_nodes = metrics["driver_nodes"]
        drivers_by_year[str(year)] = sorted(driver_nodes)

        print(
            f"[{year}] driver_count={len(driver_nodes):,} "
            f"driver_fraction={metrics['driver_fraction']:.4f} "
            f"matching_size={metrics['matching_size']:,}"
        )

        rows.append({
            "year": year,
            "node_count": metrics["node_count"],
            "edge_count": metrics["edge_count"],
            "driver_count": len(driver_nodes),
            "driver_fraction": f"{metrics['driver_fraction']:.6f}",
            "matching_size": metrics["matching_size"],
            "unmatched_in": metrics["unmatched_in"],
        })

    # Write CSV summary
    with args.out.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "year",
            "node_count",
            "edge_count",
            "driver_count",
            "driver_fraction",
            "matching_size",
            "unmatched_in",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    print(f"\n[DONE] Wrote {args.out} with {len(rows)} rows")

    if args.drivers_json:
        with args.drivers_json.open("w", encoding="utf-8") as f:
            json.dump(drivers_by_year, f, indent=2)
        print(f"[DONE] Wrote driver nodes per year to {args.drivers_json}")


if __name__ == "__main__":
    main()
