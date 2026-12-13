from __future__ import annotations

from collections import Counter
import json
import logging
import math
from pathlib import Path

import networkx as nx
import sumolib

from .algorithm import (
    build_partition_adjacency,
    build_partition_lookup,
    compute_partition_weights,
    connectivity_preserved,
    rebalance_partitions,
)
from .routing import parse_vehicle_routes


logger = logging.getLogger(__name__)
MIN_EDGE_WEIGHT = 1e-6
SHORT_EDGE_THRESHOLD = 100.0
MAX_SHORT_EDGE_PASSES = 10
NODE_EDGE_USAGE_SHARE = 0.5


def _parse_route_statistics(route_file: str | Path) -> tuple[Counter[str], Counter[str]]:
    edge_usage: Counter[str] = Counter()
    start_edges: Counter[str] = Counter()
    for edge_ids in parse_vehicle_routes(route_file).values():
        start_edges[edge_ids[0]] += 1
        edge_usage.update(edge_ids)
    return edge_usage, start_edges


def _build_node_usage(
    edge_usage: Counter[str],
    start_edges: Counter[str],
    network_edges: dict[str, tuple[str, str, float]],
) -> dict[str, float]:
    node_usage: Counter[str] = Counter()
    for edge_id, usage in edge_usage.items():
        edge_data = network_edges.get(edge_id)
        if edge_data is None:
            continue
        from_node, to_node, _ = edge_data
        weighted_usage = float(usage) * NODE_EDGE_USAGE_SHARE
        node_usage[from_node] += weighted_usage
        node_usage[to_node] += weighted_usage

    for edge_id, usage in start_edges.items():
        edge_data = network_edges.get(edge_id)
        if edge_data is None:
            continue
        from_node, _, _ = edge_data
        node_usage[from_node] += float(usage)

    return dict(node_usage)


def _build_partition_graph(
    net_file: str | Path, route_file: str | Path,
    *, edge_workloads: dict[str, float] | None = None,
) -> tuple[nx.Graph, dict[str, tuple[str, str, float]]]:
    net = sumolib.net.readNet(str(net_file))
    edge_usage, start_edges = _parse_route_statistics(route_file)

    graph = nx.Graph()
    network_edges: dict[str, tuple[str, str, float]] = {}
    for edge in net.getEdges():
        edge_id = edge.getID()
        from_node = edge.getFromNode().getID()
        to_node = edge.getToNode().getID()
        network_edges[edge_id] = (from_node, to_node, float(edge.getLength()))

    node_usage = _build_node_usage(edge_usage, start_edges, network_edges)

    for node in net.getNodes():
        node_id = node.getID()
        graph.add_node(
            node_id,
            weight=1.0,
            traffic=float(node_usage.get(node_id, 0.0)),
            pos=node.getCoord(),
        )

    for edge in net.getEdges():
        edge_id = edge.getID()
        from_node = edge.getFromNode().getID()
        to_node = edge.getToNode().getID()
        length = max(float(edge.getLength()), 1.0)
        volume = float(edge_usage.get(edge_id, 0))
        work = volume * (1 + length / max(edge.getSpeed(), 1.0))
        if edge_workloads is not None:
            work = float(edge_workloads.get(edge_id, work))
            if not math.isfinite(work) or work < 0:
                raise ValueError(f"Invalid partition workload for edge {edge_id}: {work}")
        graph.nodes[from_node]["weight"] += work + start_edges.get(edge_id, 0)
        cost = max(volume * (1 + volume / (1800 * max(edge.getLaneNumber(), 1))), MIN_EDGE_WEIGHT)
        if not graph.has_edge(from_node, to_node):
            graph.add_edge(from_node, to_node, weight=0.0, traffic=0.0, road_ids=set(),
                           length=length, speed=float(edge.getSpeed()))
        data = graph[from_node][to_node]
        data["weight"] += cost
        data["traffic"] += volume
        data["road_ids"].add(edge_id.lstrip("-").split("#", 1)[0])
        data["length"] = min(data["length"], length)
        data["speed"] = max(data["speed"], float(edge.getSpeed()))

    return graph, network_edges


def _group_busy_roads(graph: nx.Graph, partitions: int) -> nx.Graph:
    """Keep busy junction neighborhoods and corridor pieces indivisible."""
    parent = {node: node for node in graph}
    active = set(graph)
    work = {node: max(1.0, data.get("weight", 1.0)) for node, data in graph.nodes(data=True)}
    remaining = len(graph)
    average = sum(work.values()) / partitions

    def find(node):
        root = node
        while root != parent[root]:
            root = parent[root]
        while node != root:
            previous = node
            node = parent[node]
            parent[previous] = root
        return root

    def join(nodes, limit):
        nonlocal remaining
        roots = sorted({find(node) for node in nodes})
        if len(roots) <= 1 or remaining - len(roots) + 1 < partitions:
            return
        total = sum(work[root] for root in roots)
        if total > limit:
            return
        if total > 0.40 * average:
            loads = [0.0] * partitions
            items = [work[root] for root in active.difference(roots)]
            items.append(total)
            for item in sorted(items, reverse=True):
                index = min(range(partitions), key=loads.__getitem__)
                loads[index] += item
            if max(loads) > 1.10 * average:
                return
        root = roots[0]
        for other in roots[1:]:
            parent[other] = root
        work[root] = total
        active.difference_update(roots)
        active.add(root)
        remaining -= len(roots) - 1

    flows = sorted(data.get("traffic", 0.0) for _, _, data in graph.edges(data=True)
                   if data.get("traffic", 0.0) > 0)
    threshold = flows[int(0.75 * (len(flows) - 1))] if flows else math.inf
    families: dict[str, nx.Graph] = {}
    for source, target, data in graph.edges(data=True):
        if data.get("traffic", 0.0) <= 0:
            continue
        for family in data.get("road_ids", set()):
            families.setdefault(family, nx.Graph()).add_edge(source, target)
    corridors = [
        component
        for family in families.values()
        for component in nx.connected_components(family)
    ]
    corridors.sort(key=lambda nodes: (
        -sum(graph.nodes[node].get("traffic", 0.0) for node in nodes), sorted(nodes),
    ))
    for corridor in corridors:
        join(corridor, 1.05 * average)

    junctions = sorted(graph, key=lambda node: (-graph.nodes[node].get("traffic", 0.0), node))
    for node in junctions:
        arms = [neighbor for neighbor, data in graph[node].items()
                if data.get("traffic", 0.0) >= threshold]
        if len(arms) >= 2:
            join([node, *arms], 1.05 * average)

    roads = []
    for source, target, data in graph.edges(data=True):
        families = data.get("road_ids", set())
        continuous = any(
            families.intersection(other.get("road_ids", set()))
            for node, peer in ((source, target), (target, source))
            for neighbor, other in graph[node].items() if neighbor != peer
        )
        roads.append((source, target, data, continuous))
    roads.sort(key=lambda edge: (-edge[2].get("traffic", 0.0) * (1 + edge[3]), edge[0], edge[1]))
    for source, target, data, _ in roads:
        if data.get("traffic", 0.0) >= threshold and (
            data.get("speed", 30.0) >= 13.89 or data.get("length", 100.0) < SHORT_EDGE_THRESHOLD
        ):
            join([source, target], 0.65 * average)

    coarse = nx.Graph()
    for node, data in graph.nodes(data=True):
        root = find(node)
        if root not in coarse:
            coarse.add_node(root, members=[], weight=0.0)
        coarse.nodes[root]["members"].append(node)
        coarse.nodes[root]["weight"] += max(1.0, data.get("weight", 1.0))
    for source, target, data in graph.edges(data=True):
        a, b = find(source), find(target)
        if a == b:
            continue
        weight = coarse[a][b]["weight"] if coarse.has_edge(a, b) else 0.0
        coarse.add_edge(a, b, weight=weight + data["weight"])
    return coarse


def _round_robin_partition(nodes: list[str], partitions: int) -> dict[int, list[str]]:
    result = {partition_id: [] for partition_id in range(partitions)}
    for index, node in enumerate(nodes):
        result[index % partitions].append(node)
    return result


def _run_leiden_partition(graph: nx.Graph, partitions: int, *, seed: int = 42) -> dict[int, list[str]]:
    if partitions > graph.number_of_nodes():
        raise ValueError(f"Cannot create {partitions} partitions from {graph.number_of_nodes()} nodes")

    try:
        import igraph as ig
        import leidenalg as la
    except ModuleNotFoundError:
        logger.warning("igraph/leidenalg not installed, falling back to round-robin partitioning")
        return _round_robin_partition(list(graph.nodes()), min(partitions, graph.number_of_nodes()))

    nodes = list(graph.nodes())
    if partitions >= len(nodes):
        return {index: [node] for index, node in enumerate(nodes)}

    node_index = {node: idx for idx, node in enumerate(nodes)}
    ig_graph = ig.Graph()
    ig_graph.add_vertices(nodes)
    ig_graph.add_edges(
        [(node_index[source], node_index[target]) for source, target in graph.edges()]
    )
    ig_graph.es["weight"] = [graph[source][target]["weight"] for source, target in graph.edges()]

    total_work = sum(max(1.0, graph.nodes[node].get("weight", 1.0)) for node in nodes)
    sizes = [max(1, round(10000 * partitions * graph.nodes[node].get("weight", 1.0) / total_work))
             for node in nodes]
    max_community_size = max(max(sizes), math.ceil(1.10 * sum(sizes) / partitions))
    membership = [0] * len(nodes)
    loads = [0] * partitions
    fixed = [False] * len(nodes)
    for node_index_value in sorted(range(len(nodes)), key=lambda index: (-sizes[index], index)):
        rank = min(range(partitions), key=loads.__getitem__)
        membership[node_index_value] = rank
        fixed[node_index_value] = loads[rank] == 0
        loads[rank] += sizes[node_index_value]
    max_community_size = max(max_community_size, max(loads))
    partition_result = la.CPMVertexPartition(
        ig_graph,
        initial_membership=membership,
        weights="weight",
        node_sizes=sizes,
        resolution_parameter=0,
    )
    optimiser = la.Optimiser()
    optimiser.set_rng_seed(seed)
    optimiser.max_comm_size = max_community_size
    optimiser.consider_empty_community = False
    optimiser.optimise_partition(partition_result, n_iterations=4, is_membership_fixed=fixed)

    communities: dict[int, list[str]] = {}
    for node_index_value, community_id in enumerate(partition_result.membership):
        communities.setdefault(community_id, []).append(nodes[node_index_value])
    return communities


def _merge_smallest_partition(
    graph: nx.Graph, partitions: dict[int, list[str]]
) -> dict[int, list[str]]:
    adjacency = build_partition_adjacency(graph, partitions)
    partition_weights = compute_partition_weights(graph, partitions)
    smallest_partition = min(
        partitions,
        key=lambda partition_id: (
            partition_weights.get(partition_id, 0.0),
            len(partitions[partition_id]),
        ),
    )
    neighbors = adjacency.get(smallest_partition, set())
    if neighbors:
        lookup = build_partition_lookup(partitions)
        connections = Counter()
        for node in partitions[smallest_partition]:
            for neighbor, data in graph[node].items():
                if lookup[neighbor] != smallest_partition:
                    connections[lookup[neighbor]] += data["weight"]
        limit = 1.15 * sum(partition_weights.values()) / max(len(partitions) - 1, 1)
        target_partition = min(neighbors, key=lambda partition_id: (
            max(0.0, partition_weights[partition_id] + partition_weights[smallest_partition] - limit),
            -connections[partition_id],
            partition_weights[partition_id],
            partition_id,
        ))
    else:
        target_partition = min(
            (partition_id for partition_id in partitions if partition_id != smallest_partition),
            key=lambda partition_id: partition_weights.get(partition_id, 0.0),
        )

    merged = {
        partition_id: list(nodes)
        for partition_id, nodes in partitions.items()
        if partition_id != smallest_partition
    }
    merged[target_partition].extend(partitions[smallest_partition])
    return {
        new_partition_id: list(nodes)
        for new_partition_id, nodes in enumerate(merged.values())
    }


def _split_largest_partition(
    graph: nx.Graph, partitions: dict[int, list[str]]
) -> dict[int, list[str]]:
    largest_partition = max(partitions, key=lambda partition_id: len(partitions[partition_id]))
    nodes = list(partitions[largest_partition])
    if len(nodes) <= 1:
        return partitions

    subgraph = graph.subgraph(nodes)
    seed_a = max(nodes, key=lambda node: subgraph.degree(node))
    distances = nx.single_source_shortest_path_length(subgraph, seed_a)
    seed_b = max(nodes, key=lambda node: distances.get(node, 0))
    if seed_a == seed_b:
        midpoint = len(nodes) // 2
        group_a = nodes[:midpoint]
        group_b = nodes[midpoint:]
    else:
        dist_a = nx.single_source_shortest_path_length(subgraph, seed_a)
        dist_b = nx.single_source_shortest_path_length(subgraph, seed_b)
        group_a: list[str] = []
        group_b: list[str] = []
        for node in nodes:
            distance_a = dist_a.get(node, math.inf)
            distance_b = dist_b.get(node, math.inf)
            if distance_a < distance_b:
                group_a.append(node)
            elif distance_b < distance_a:
                group_b.append(node)
            elif len(group_a) <= len(group_b):
                group_a.append(node)
            else:
                group_b.append(node)

    if not group_a or not group_b:
        midpoint = len(nodes) // 2
        group_a = nodes[:midpoint]
        group_b = nodes[midpoint:]

    result = {
        partition_id: list(partition_nodes)
        for partition_id, partition_nodes in partitions.items()
        if partition_id != largest_partition
    }
    next_partition_id = max(result, default=-1) + 1
    result[next_partition_id] = group_a
    result[next_partition_id + 1] = group_b
    return {
        new_partition_id: list(partition_nodes)
        for new_partition_id, partition_nodes in enumerate(result.values())
    }


def _normalize_partition_count(
    graph: nx.Graph, partitions: dict[int, list[str]], target_partitions: int
) -> dict[int, list[str]]:
    normalized = {partition_id: list(nodes) for partition_id, nodes in partitions.items()}
    if not normalized:
        return normalized

    while len(normalized) > target_partitions:
        normalized = _merge_smallest_partition(graph, normalized)
    while len(normalized) < target_partitions:
        updated = _split_largest_partition(graph, normalized)
        if updated == normalized:
            break
        normalized = updated
    return normalized


def _reduce_short_cross_edges(
    graph: nx.Graph,
    partitions: dict[int, list[str]],
    network_edges: dict[str, tuple[str, str, float]],
    threshold: float = SHORT_EDGE_THRESHOLD,
    max_passes: int = MAX_SHORT_EDGE_PASSES,
) -> dict[int, list[str]]:
    adjusted = {partition_id: list(nodes) for partition_id, nodes in partitions.items()}
    for _ in range(max_passes):
        lookup = build_partition_lookup(adjusted)
        moved = False
        for _, (from_node, to_node, length) in network_edges.items():
            if length >= threshold:
                continue

            from_partition = lookup.get(from_node)
            to_partition = lookup.get(to_node)
            if from_partition is None or to_partition is None or from_partition == to_partition:
                continue

            if connectivity_preserved(graph, adjusted[from_partition], from_node):
                adjusted[from_partition].remove(from_node)
                adjusted[to_partition].append(from_node)
                moved = True
                break

            if connectivity_preserved(graph, adjusted[to_partition], to_node):
                adjusted[to_partition].remove(to_node)
                adjusted[from_partition].append(to_node)
                moved = True
                break

        if not moved:
            break
    return {
        partition_id: list(nodes)
        for partition_id, nodes in enumerate(adjusted.values())
    }


def _write_partition_neighbors(
    route_file: str | Path, graph: nx.Graph, partitions: dict[int, list[str]]
) -> None:
    adjacency = build_partition_adjacency(graph, partitions)
    output_path = Path(route_file).with_name("partitions_neighbors.json")
    output_path.write_text(
        json.dumps(
            {
                str(partition_id): sorted(neighbors)
                for partition_id, neighbors in adjacency.items()
            },
            indent=2,
        ),
        encoding="utf-8",
    )


def partition(
    net_file: str | Path, route_file: str | Path, partitions: int,
    *, edge_workloads: dict[str, float] | None = None, seed: int = 42,
) -> dict[int, list[str]]:
    if partitions <= 0:
        raise ValueError("`partitions` must be greater than zero.")

    graph, _ = _build_partition_graph(net_file, route_file, edge_workloads=edge_workloads)
    if graph.number_of_nodes() == 0:
        return {}

    if partitions > graph.number_of_nodes():
        raise ValueError(f"Cannot create {partitions} partitions from {graph.number_of_nodes()} nodes")
    coarse = _group_busy_roads(graph, partitions)
    initial_partitions = _run_leiden_partition(coarse, partitions, seed=seed)
    normalized_partitions = _normalize_partition_count(coarse, initial_partitions, partitions)
    balanced_partitions = rebalance_partitions(coarse, normalized_partitions)
    final_partitions = {
        rank: [node for group in groups for node in coarse.nodes[group]["members"]]
        for rank, groups in balanced_partitions.items()
    }
    if set(final_partitions) != set(range(partitions)):
        raise ValueError(f"Partitioning produced {len(final_partitions)} of {partitions} requested partitions")

    _write_partition_neighbors(route_file, graph, final_partitions)
    logger.info(
        "Created %s partitions with weights %s",
        len(final_partitions),
        compute_partition_weights(graph, final_partitions),
    )
    return final_partitions
