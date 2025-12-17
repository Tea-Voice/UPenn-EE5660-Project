from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Set, Tuple

import networkx as nx


@dataclass(frozen=True)
class PaperMetadata:
    paper_id: str
    date: datetime
    year: int
    month: int
    date_index: Decimal

    @staticmethod
    def from_fields(paper_id: str, date_str: str) -> Optional["PaperMetadata"]:
        try:
            parsed = datetime.strptime(date_str, "%Y-%m-%d")
        except ValueError:
            return None
        year = parsed.year
        month = parsed.month
        # Store 1993.01 style index using Decimal to avoid float artifacts.
        date_index = (
            Decimal(year)
            + (Decimal(month) / Decimal(100))
        ).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        return PaperMetadata(
            paper_id=paper_id,
            date=parsed,
            year=year,
            month=month,
            date_index=date_index,
        )


def load_dates(path: Path) -> Dict[str, PaperMetadata]:
    metadata: Dict[str, PaperMetadata] = {}
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.strip().split()
            if len(parts) != 2:
                continue
            paper_id, date_str = parts
            meta = PaperMetadata.from_fields(paper_id, date_str)
            if meta is not None:
                metadata[paper_id] = meta
    return metadata


def load_graph(edge_path: Path, metadata: Mapping[str, PaperMetadata]) -> nx.DiGraph:
    graph = nx.DiGraph()
    seen_edges: Set[Tuple[str, str]] = set()
    with edge_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line or line.startswith("#"):
                continue
            parts = line.strip().split()
            if len(parts) != 2:
                continue
            source, target = parts
            if source == target:
                continue  # Remove self-edges
            if source not in metadata or target not in metadata:
                continue  # Ensure both nodes have valid dates
            edge = (source, target)
            if edge in seen_edges:
                continue
            seen_edges.add(edge)
            graph.add_edge(*edge)
    for node in graph.nodes():
        meta = metadata[node]
        graph.nodes[node]["date"] = meta.date
        graph.nodes[node]["year"] = meta.year
        graph.nodes[node]["month"] = meta.month
        graph.nodes[node]["date_index"] = float(meta.date_index)
    return graph


def build_yearly_slices(
    graph: nx.DiGraph, metadata: Mapping[str, PaperMetadata]
) -> Tuple[Dict[int, nx.DiGraph], Dict[int, Set[str]]]:
    nodes_by_year: Dict[int, Set[str]] = defaultdict(set)
    for node, meta in metadata.items():
        if node in graph:
            nodes_by_year[meta.year].add(node)
    years = sorted(nodes_by_year)
    slices: Dict[int, nx.DiGraph] = {}
    cumulative_nodes: Set[str] = set()
    for year in years:
        cumulative_nodes.update(nodes_by_year[year])
        slices[year] = graph.subgraph(cumulative_nodes).copy()
    return slices, nodes_by_year


def build_sliding_window_slices(
    graph: nx.DiGraph,
    metadata: Mapping[str, PaperMetadata],
    window: int = 3,
) -> Dict[int, nx.DiGraph]:
    half_window = window // 2
    years = sorted({meta.year for meta in metadata.values() if meta.paper_id in graph})
    slices: Dict[int, nx.DiGraph] = {}
    for year in years:
        start_year = year - half_window
        end_year = year + half_window
        window_nodes = [
            meta.paper_id
            for meta in metadata.values()
            if meta.paper_id in graph and start_year <= meta.year <= end_year
        ]
        slices[year] = graph.subgraph(window_nodes).copy()
    return slices


def _highest_core_nodes(core_numbers: Mapping[str, int]) -> Set[str]:
    if not core_numbers:
        return set()
    max_core = max(core_numbers.values())
    if max_core > 0:
        return {node for node, coreness in core_numbers.items() if coreness == max_core}
    # If everything is zero, we treat the graph as too sparse and return empty set.
    return set()


def compute_core_metrics(
    slices: Mapping[int, nx.DiGraph]
) -> Tuple[Dict[int, Dict[str, float]], Dict[int, Dict[str, int]]]:
    metrics: Dict[int, Dict[str, float]] = {}
    membership: Dict[int, Dict[str, int]] = {}
    for year, subgraph in sorted(slices.items()):
        node_count = subgraph.number_of_nodes()
        if node_count == 0:
            metrics[year] = {
                "core_fraction": 0.0,
                "core_density": 0.0,
                "core_size": 0,
                "node_count": 0,
                "edge_count": 0,
            }
            membership[year] = {}
            continue
        undirected = subgraph.to_undirected()
        core_numbers = nx.core_number(undirected)
        core_nodes = _highest_core_nodes(core_numbers)
        core_size = len(core_nodes)
        if core_size == 0 and node_count > 0:
            # Treat the graph as having no discernible core; default to empty membership.
            membership_map = {node: 0 for node in subgraph.nodes()}
            metrics[year] = {
                "core_fraction": 0.0,
                "core_density": 0.0,
                "core_size": 0,
                "node_count": node_count,
                "edge_count": subgraph.number_of_edges(),
            }
            membership[year] = membership_map
            continue
        membership_map = {node: (1 if node in core_nodes else 0) for node in subgraph.nodes()}
        core_edges = sum(
            1 for u, v in subgraph.edges() if membership_map[u] == 1 and membership_map[v] == 1
        )
        possible_core_edges = core_size * (core_size - 1)
        core_density = core_edges / possible_core_edges if possible_core_edges else 0.0
        metrics[year] = {
            "core_fraction": core_size / node_count,
            "core_density": core_density,
            "core_size": core_size,
            "node_count": node_count,
            "edge_count": subgraph.number_of_edges(),
        }
        membership[year] = membership_map
    return metrics, membership


def compute_innovation_index(
    base_graph: nx.DiGraph,
    metadata: Mapping[str, PaperMetadata],
    nodes_by_year: Mapping[int, Set[str]],
    membership: Mapping[int, Mapping[str, int]],
) -> Dict[int, Dict[str, Optional[float]]]:
    innovation: Dict[int, Dict[str, Optional[float]]] = {}
    sorted_years = sorted(nodes_by_year)
    for year in sorted_years:
        new_nodes = nodes_by_year.get(year, set())
        if not new_nodes:
            innovation[year] = {
                "innovation_index": None,
                "citations_to_core": 0,
                "citations_to_periphery": 0,
                "citation_count": 0,
            }
            continue
        prior_years = [y for y in membership.keys() if y < year]
        if not prior_years:
            innovation[year] = {
                "innovation_index": None,
                "citations_to_core": 0,
                "citations_to_periphery": 0,
                "citation_count": 0,
            }
            continue
        prev_year = max(prior_years)
        core_labels = membership[prev_year]
        citations_to_core = 0
        citations_to_periphery = 0
        total_citations = 0
        for node in new_nodes:
            for _, target in base_graph.out_edges(node):
                target_meta = metadata.get(target)
                if target_meta is None:
                    continue
                if target_meta.year >= year:
                    continue  # Only consider citations to prior work
                total_citations += 1
                if core_labels.get(target, 0) == 1:
                    citations_to_core += 1
                else:
                    citations_to_periphery += 1
        if total_citations == 0:
            innovation_index = None
        else:
            innovation_index = citations_to_periphery / total_citations
        innovation[year] = {
            "innovation_index": innovation_index,
            "citations_to_core": citations_to_core,
            "citations_to_periphery": citations_to_periphery,
            "citation_count": total_citations,
        }
    return innovation


def compute_correlation(
    core_metrics: Mapping[int, Mapping[str, float]],
    innovation_metrics: Mapping[int, Mapping[str, Optional[float]]],
) -> Optional[float]:
    paired: List[Tuple[float, float]] = []
    for year in sorted(core_metrics):
        innovation = innovation_metrics.get(year)
        if not innovation:
            continue
        innovation_index = innovation.get("innovation_index")
        core_fraction = core_metrics[year].get("core_fraction")
        if innovation_index is None or core_fraction is None:
            continue
        paired.append((core_fraction, innovation_index))
    if len(paired) < 2:
        return None
    core_values, innovation_values = zip(*paired)
    mean_core = sum(core_values) / len(core_values)
    mean_innovation = sum(innovation_values) / len(innovation_values)
    numerator = sum(
        (c - mean_core) * (i - mean_innovation) for c, i in paired
    )
    denominator_core = math.sqrt(sum((c - mean_core) ** 2 for c in core_values))
    denominator_innovation = math.sqrt(sum((i - mean_innovation) ** 2 for i in innovation_values))
    if denominator_core == 0 or denominator_innovation == 0:
        return None
    return numerator / (denominator_core * denominator_innovation)


def write_core_metrics(path: Path, core_metrics: Mapping[int, Mapping[str, float]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        fieldnames = ["year", "core_fraction", "core_density", "core_size", "node_count", "edge_count"]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for year in sorted(core_metrics):
            row = {"year": year}
            row.update(core_metrics[year])
            writer.writerow(row)


def write_innovation_metrics(
    path: Path, innovation_metrics: Mapping[int, Mapping[str, Optional[float]]]
) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        fieldnames = [
            "year",
            "innovation_index",
            "citations_to_core",
            "citations_to_periphery",
            "citation_count",
        ]
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for year in sorted(innovation_metrics):
            row = {"year": year}
            row.update(innovation_metrics[year])
            writer.writerow(row)


def write_membership_json(
    path: Path,
    membership: Mapping[int, Mapping[str, int]],
) -> None:
    serializable = {
        str(year): membership_map for year, membership_map in membership.items()
    }
    with path.open("w", encoding="utf-8") as fh:
        json.dump(serializable, fh, indent=2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze the Cit-HepPh citation network.")
    parser.add_argument(
        "--edges",
        type=Path,
        default=Path("Cit-HepPh.txt"),
        help="Path to Cit-HepPh.txt edge list.",
    )
    parser.add_argument(
        "--dates",
        type=Path,
        default=Path("cit-HepPh-dates.txt"),
        help="Path to cit-HepPh-dates.txt metadata file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs"),
        help="Directory to write derived datasets.",
    )
    parser.add_argument(
        "--window",
        type=int,
        default=3,
        help="Sliding window size in years (must be odd).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.window % 2 == 0 or args.window < 1:
        raise ValueError("Sliding window size must be an odd positive integer.")

    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    metadata = load_dates(args.dates)
    graph = load_graph(args.edges, metadata)
    yearly_slices, nodes_by_year = build_yearly_slices(graph, metadata)
    sliding_slices = build_sliding_window_slices(graph, metadata, args.window)
    core_metrics, membership = compute_core_metrics(yearly_slices)
    innovation_metrics = compute_innovation_index(graph, metadata, nodes_by_year, membership)
    correlation = compute_correlation(core_metrics, innovation_metrics)

    write_core_metrics(output_dir / "core_metrics.csv", core_metrics)
    write_innovation_metrics(output_dir / "innovation_metrics.csv", innovation_metrics)
    write_membership_json(output_dir / "core_membership.json", membership)

    sliding_metadata = {
        str(year): {
            "node_count": subgraph.number_of_nodes(),
            "edge_count": subgraph.number_of_edges(),
        }
        for year, subgraph in sliding_slices.items()
    }
    summary = {
        "correlation": correlation,
        "core_metrics_years": sorted(core_metrics),
        "innovation_metrics_years": sorted(innovation_metrics),
        "sliding_window_summary": sliding_metadata,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)


if __name__ == "__main__":
    main()
