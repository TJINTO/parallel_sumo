from __future__ import annotations

import networkx as nx


def build_partition_lookup(partitions: dict[int, list[str]]) -> dict[str, int]:
    lookup: dict[str, int] = {}
    for partition_id, nodes in partitions.items():
        for node in nodes:
            lookup[node] = partition_id
    return lookup


def compute_partition_weights(graph: nx.Graph, partitions: dict[int, list[str]]) -> dict[int, float]:
    weights: dict[int, float] = {}
    for partition_id, nodes in partitions.items():
        weights[partition_id] = sum(
            max(1.0, float(graph.nodes[node].get("weight", 0.0)))
            for node in nodes
        )
    return weights


def build_partition_adjacency(graph: nx.Graph, partitions: dict[int, list[str]]) -> dict[int, set[int]]:
    lookup = build_partition_lookup(partitions)
    adjacency: dict[int, set[int]] = {partition_id: set() for partition_id in partitions}
    for source_node, target_node in graph.edges():
        source_partition = lookup.get(source_node)
        target_partition = lookup.get(target_node)
        if source_partition is None or target_partition is None:
            continue
        if source_partition == target_partition:
            continue
        adjacency[source_partition].add(target_partition)
        adjacency[target_partition].add(source_partition)
    return adjacency


def boundary_nodes(
    graph: nx.Graph,
    partitions: dict[int, list[str]],
    source_partition: int,
    target_partition: int,
) -> list[str]:
    source_nodes = set(partitions[source_partition])
    target_nodes = set(partitions[target_partition])
    result: list[str] = []
    for node in source_nodes:
        if any(neighbor in target_nodes for neighbor in graph.neighbors(node)):
            result.append(node)
    return result


def connectivity_preserved(graph: nx.Graph, partition_nodes: list[str], removed_node: str) -> bool:
    remaining_nodes = set(partition_nodes)
    remaining_nodes.discard(removed_node)
    if not remaining_nodes:
        return True
    if nx.is_connected(graph.subgraph(remaining_nodes)):
        return True
    # Leiden/initial packing can already contain several connected components.
    # Permit moving an island without requiring one move to join every island.
    # A connected source still cannot be fragmented by removing an articulation.
    return nx.number_connected_components(graph.subgraph(remaining_nodes)) <= nx.number_connected_components(
        graph.subgraph(partition_nodes)
    )


def _choose_best_boundary_move(
    graph: nx.Graph,
    partitions: dict[int, list[str]],
    partition_weights: dict[int, float],
    source_partition: int,
    target_partition: int,
) -> str | None:
    current_gap = abs(
        partition_weights[source_partition] - partition_weights[target_partition]
    )
    best_node = None
    best_improvement = 0.0
    source_nodes = set(partitions[source_partition])
    target_nodes = set(partitions[target_partition])

    for node in boundary_nodes(graph, partitions, source_partition, target_partition):
        if not connectivity_preserved(graph, partitions[source_partition], node):
            continue
        cut_delta = sum(
            float(data.get("weight", 1.0)) * (1 if neighbor in source_nodes else -1 if neighbor in target_nodes else 0)
            for neighbor, data in graph[node].items()
        )
        if cut_delta > 1e-9:
            continue

        node_weight = max(1.0, float(graph.nodes[node].get("weight", 0.0)))
        new_gap = abs(
            (partition_weights[source_partition] - node_weight)
            - (partition_weights[target_partition] + node_weight)
        )
        improvement = current_gap - new_gap
        if improvement > best_improvement:
            best_improvement = improvement
            best_node = node

    return best_node


def rebalance_partitions(
    graph: nx.Graph,
    partitions: dict[int, list[str]],
    max_iterations: int = 200,
) -> dict[int, list[str]]:
    rebalanced = {partition_id: list(nodes) for partition_id, nodes in partitions.items()}

    for _ in range(max_iterations):
        partition_weights = compute_partition_weights(graph, rebalanced)
        if not partition_weights:
            break

        heaviest_partition = max(partition_weights, key=partition_weights.get)
        lightest_partition = min(partition_weights, key=partition_weights.get)
        if (
            partition_weights[heaviest_partition]
            <= partition_weights[lightest_partition] + 1.0
        ):
            break

        adjacency = build_partition_adjacency(graph, rebalanced)
        moved = False
        for source_partition in sorted(partition_weights, key=lambda pid: (-partition_weights[pid], pid)):
            candidate_partitions = sorted(
                adjacency[source_partition],
                key=lambda partition_id: (partition_weights[partition_id], partition_id),
            )
            for target_partition in candidate_partitions:
                candidate = _choose_best_boundary_move(
                    graph, rebalanced, partition_weights, source_partition, target_partition,
                )
                if candidate is None:
                    continue

                rebalanced[source_partition].remove(candidate)
                rebalanced[target_partition].append(candidate)
                moved = True
                break
            if moved:
                break

        if not moved:
            break

    return {
        new_partition_id: list(nodes)
        for new_partition_id, nodes in enumerate(rebalanced.values())
    }
