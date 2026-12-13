"""KLeiden port of k_leiden_ad2.py and algorithm_v3.py from parallel_sumo.

The original find_partition call uses unweighted CPM. Vehicle origins supply
the boundary-adjustment weights. Keep this separate from the newer weighted
corridor partitioner, including its optional fallback when Leiden is missing.
"""
from __future__ import annotations

from collections import Counter, deque
import heapq
import math
from pathlib import Path
import random

import networkx as nx
import sumolib

from .algorithm import build_partition_adjacency, build_partition_lookup
from .routing import parse_vehicle_routes


def _initial_groups(graph, k, seed):
    import igraph as ig
    import leidenalg as la

    nodes = list(graph)
    index = {node: i for i, node in enumerate(nodes)}
    native = ig.Graph(n=len(nodes), edges=[(index[u], index[v]) for u, v in graph.edges()])
    membership = la.find_partition(
        native, la.CPMVertexPartition, resolution_parameter=0.01,
        seed=seed, max_comm_size=len(nodes) // k,
    ).membership
    groups = {}
    for node, group in zip(nodes, membership):
        groups.setdefault(group, []).append(node)
    return groups


def merge_to_k(graph, groups, k):
    """Join the smallest community to its smallest neighbor until k remain."""
    if not 1 <= k <= len(groups):
        raise ValueError("Cannot obtain the requested partition count by merging")
    # New IDs increase monotonically. As in the original, a merged group
    # goes last and the remaining groups retain their insertion order.
    parts = dict(enumerate(list(nodes) for nodes in groups.values()))
    owner = build_partition_lookup(parts)
    queue = [(len(nodes), group) for group, nodes in parts.items()]
    heapq.heapify(queue)
    new = len(parts)
    while len(parts) > k:
        if not queue:
            raise ValueError("More connected components than requested partitions")
        _, first = heapq.heappop(queue)
        if first not in parts:
            continue
        # The reference reindexes after each merge, then resolves equal-sized
        # neighbors by iterating a set of those *current* integer IDs. Sorting
        # stable group IDs changes some ties and all later boundary choices.
        ordered = list(parts)
        current = {g: i for i, g in enumerate(ordered)}
        peers = {current[owner[v]] for u in parts[first] for v in graph[u] if owner[v] != first}
        if not peers:
            continue
        second = ordered[min(peers, key=lambda i: len(parts[ordered[i]]))]
        parts[new] = parts.pop(first) + parts.pop(second)
        for node in parts[new]:
            owner[node] = new
        heapq.heappush(queue, (len(parts[new]), new))
        new += 1
    return dict(enumerate(parts.values()))


def _move_boundary(graph, parts, source, target, node):
    """Carry small detached branches with the node, or reject the move."""
    if len(parts[source]) <= 1:
        return False
    remaining = [v for v in parts[source] if v != node]
    pieces = list(nx.connected_components(graph.subgraph(remaining)))
    largest = max(pieces, key=len)
    if len(pieces) > 1 and len(largest) < 2 * min(map(len, pieces)):
        return False
    parts[source] = [v for v in remaining if v in largest]
    parts[target].append(node)
    parts[target].extend(v for v in remaining if v not in largest)
    return True


def adjust_boundaries(graph, groups, *, seed, threshold=10, temperature=100., cooling=.95):
    """Use the original gap-dependent random vs heaviest boundary choice."""
    rng = random.Random(seed)
    parts = {p: list(nodes) for p, nodes in groups.items()}
    history = deque(maxlen=6)
    temp = temperature
    weights = nx.get_node_attributes(graph, "weight")
    loads = {p: sum(weights[node] for node in nodes) for p, nodes in parts.items()}
    # Bound degenerate cycles on zero-demand roads. The original recursively
    # restarted a cooling round at a reversal or an unchanged load.
    for _ in range(max(6, 2 * len(graph))):
        adjacency = build_partition_adjacency(graph, parts)
        pairs = ((p, q) for p in parts for q in sorted(adjacency[p]) if p < q)
        pair = max(pairs, key=lambda pq: abs(loads[pq[0]] - loads[pq[1]]), default=None)
        if pair is None:
            break
        high, low = sorted(pair, key=loads.get, reverse=True)
        gap = loads[high] - loads[low]
        if gap <= threshold:
            break
        target = set(parts[low])
        candidates = [n for n in parts[high] if not target.isdisjoint(graph[n])]
        if rng.random() < math.exp(-gap / max(temp, 1e-12)):
            node = rng.choice(candidates)
        else:
            node = max(candidates, key=weights.get)
        before = loads[high]
        if _move_boundary(graph, parts, high, low, node):
            loads[high] = sum(weights[n] for n in parts[high])
            loads[low] += before - loads[high]
        if loads[high] <= loads[low] or loads[high] == before:
            history.append(tuple(loads.values()))
            if len(history) == 6 and history[0] == history[2] == history[4]:
                break
            temp = temperature
        else:
            temp *= cooling
    return parts


def adjust_short_edges(graph, groups, edges, threshold=100.):
    """Follow the original directed scan and stop after five stable cut counts."""
    parts = {p: list(nodes) for p, nodes in groups.items()}
    owner = build_partition_lookup(parts)
    moved = set()
    short = [(u, v) for u, v, length in edges.values() if length < threshold]
    counts = deque(maxlen=5)
    for _ in range(max(5, len(graph))):
        cuts = 0
        for u, v in short:
            if owner[u] == owner[v]:
                continue
            cuts += 1
            if u in moved:
                continue
            for node, peer in ((u, v), (v, u)):
                source, target = owner[node], owner[peer]
                if len(parts[source]) == 1:
                    continue
                if nx.is_connected(graph.subgraph(set(parts[source]) - {node})):
                    parts[source].remove(node)
                    parts[target].append(node)
                    owner[node] = target
                    moved.add(node)
                    break
        counts.append(cuts)
        if not cuts or (len(counts) == 5 and len(set(counts)) == 1):
            break
    return parts


def partition_network(net_file: str | Path, route_file: str | Path, k: int, *, seed: int = 42):
    net = sumolib.net.readNet(str(net_file))
    graph = nx.Graph()
    graph.add_nodes_from(n.getID() for n in net.getNodes())
    if not 1 <= k <= len(graph):
        raise ValueError(f"Cannot create {k} nonempty partitions from {len(graph)} nodes")
    edges = {e.getID(): (e.getFromNode().getID(), e.getToNode().getID(), e.getLength())
             for e in net.getEdges()}
    graph.add_edges_from((u, v) for u, v, _ in edges.values())
    if nx.number_connected_components(graph) > k:
        raise ValueError("More connected components than requested partitions")
    departures = Counter()
    for vehicle, route in parse_vehicle_routes(route_file).items():
        for edge in route:
            if edge not in edges:
                raise ValueError(f"Vehicle {vehicle!r} uses unknown edge {edge!r}")
        departures[edges[route[0]][0]] += 1
    nx.set_node_attributes(graph, {node: departures[node] for node in graph}, "weight")
    groups = merge_to_k(graph, _initial_groups(graph, k, seed), k)
    groups = adjust_boundaries(graph, groups, seed=seed)
    groups = adjust_short_edges(graph, groups, edges)
    counts = Counter(node for nodes in groups.values() for node in nodes)
    if (set(groups) != set(range(k)) or set(counts) != set(graph)
            or any(n != 1 for n in counts.values())
            or any(not nodes or not nx.is_connected(graph.subgraph(nodes)) for nodes in groups.values())):
        raise RuntimeError("KLeiden did not produce a connected, disjoint, exhaustive partition")
    return graph, groups
