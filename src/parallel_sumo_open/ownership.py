"""Persistent road-group ownership, independent of MPI and SUMO instances."""
from __future__ import annotations

import math
import heapq
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path


def _integer(value, name: str, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _nonnegative(value, name: str) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be finite and nonnegative") from error
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name} must be finite and nonnegative")
    return number


class RegionDirectory:
    """A versioned directory; moving a group changes every future lookup.

    Group membership never changes during a run. ``preview`` validates a whole
    transaction without mutating the directory, and ``commit`` publishes it in
    one replacement after all checks succeed. No simulator is created here.
    """

    def __init__(
        self, groups: dict[str, Iterable[str]], hosts: dict[str, int],
        rank_count: int, epoch: int = 0,
    ):
        self.rank_count = _integer(rank_count, "rank_count", 1)
        self.epoch = _integer(epoch, "epoch")
        self.groups: dict[str, frozenset[str]] = {}
        self.edge_to_group: dict[str, str] = {}
        for group, members in groups.items():
            if not isinstance(group, str):
                raise ValueError("group keys must be strings")
            edges = frozenset(members)
            if not edges or any(not isinstance(edge, str) for edge in edges):
                raise ValueError(f"group {group!r} must contain edge strings")
            for edge in edges:
                if edge in self.edge_to_group:
                    raise ValueError(f"edge belongs to multiple groups: {edge}")
                self.edge_to_group[edge] = group
            self.groups[group] = edges
        if hosts.keys() != self.groups.keys():
            raise ValueError("hosts must contain exactly the directory groups")
        self.hosts = dict(hosts)
        for host in self.hosts.values():
            self._check_rank(host)
        self.last_moved: dict[str, float] = {}

    def _check_rank(self, rank: int) -> None:
        _integer(rank, "rank")
        if rank >= self.rank_count:
            raise ValueError(f"rank {rank} is outside rank_count {self.rank_count}")

    def group_for_edge(self, edge: str) -> str:
        return self.edge_to_group[edge]

    def owner(self, edge: str, hosts=None) -> int:
        return (self.hosts if hosts is None else hosts)[self.group_for_edge(edge)]

    def run_end(
        self, full_route: list[str], start: int, rank: int | None = None, hosts=None,
    ) -> int:
        """Return the exclusive end of the maximal same-host route suffix run."""
        _integer(start, "start")
        if start > len(full_route):
            raise ValueError("start exceeds route length")
        if rank is not None:
            self._check_rank(rank)
        if start == len(full_route):
            return start
        if rank is None:
            rank = self.owner(full_route[start], hosts)
        end = start
        while end < len(full_route) and self.owner(full_route[end], hosts) == rank:
            end += 1
        return end

    def preview(self, moves: list[dict], expected_epoch=None) -> dict[str, int]:
        if expected_epoch is not None:
            _integer(expected_epoch, "expected_epoch")
            if expected_epoch != self.epoch:
                raise ValueError(f"stale epoch: expected {expected_epoch}, current {self.epoch}")
        new_hosts = dict(self.hosts)
        seen = set()
        for move in moves:
            if not isinstance(move, Mapping) or not {"group", "source", "target"} <= move.keys():
                raise ValueError("move requires group, source and target")
            group, source, target = move["group"], move["source"], move["target"]
            if not isinstance(group, str) or group not in self.groups:
                raise ValueError(f"unknown group: {group!r}")
            if group in seen:
                raise ValueError(f"duplicate group move: {group}")
            seen.add(group)
            self._check_rank(source)
            self._check_rank(target)
            if self.hosts[group] != source:
                raise ValueError(f"source does not own group: {group}")
            if source == target:
                raise ValueError("source and target must differ")
            new_hosts[group] = target
        return new_hosts

    def commit(self, moves: list[dict], expected_epoch: int, *, now=None) -> int:
        new_hosts = self.preview(moves, expected_epoch)
        timestamp = None if now is None else _nonnegative(now, "now")
        moved = dict(self.last_moved)
        if timestamp is not None:
            for move in moves:
                moved[move["group"]] = timestamp
        self.hosts = new_hosts
        self.last_moved = moved
        self.epoch += 1
        return self.epoch


def region_transfer_id(
    vid: str, global_index: int, source: int, target: int, epoch: int,
) -> str:
    """Identify a boundary request, including retries after ownership changes."""
    return f"region:{vid}:{global_index}:{source}:{target}:{epoch}"


def _coarsen_to_budget(coarse, budget: int):
    """Merge neighboring protected units toward a soft, bounded-size budget."""
    graph = coarse.copy()
    versions = dict.fromkeys(graph, 0)
    limit = 1.5 * sum(data["weight"] for _, data in graph.nodes(data=True)) / budget
    heap = []

    def offer(a, b):
        a, b = sorted((a, b))
        heapq.heappush(heap, (
            graph.nodes[a]["weight"] + graph.nodes[b]["weight"],
            -graph[a][b]["weight"], a, b, versions[a], versions[b],
        ))

    for a, b in graph.edges:
        offer(a, b)
    while len(graph) > budget and heap:
        weight, _, a, b, version_a, version_b = heapq.heappop(heap)
        if a not in graph or b not in graph or not graph.has_edge(a, b):
            continue
        if versions[a] != version_a or versions[b] != version_b:
            continue
        if weight > limit:
            continue
        graph.nodes[a]["members"] = graph.nodes[a]["members"] + graph.nodes[b]["members"]
        graph.nodes[a]["weight"] = weight
        for neighbor, data in list(graph[b].items()):
            if neighbor == a:
                continue
            connection = data["weight"]
            if graph.has_edge(a, neighbor):
                connection += graph[a][neighbor]["weight"]
            graph.add_edge(a, neighbor, weight=connection)
        graph.remove_node(b)
        versions[a] += 1
        for neighbor in graph[a]:
            offer(a, neighbor)
    return graph


def build_region_directory(
    network_file: str | Path, full_routes: dict[str, list[str]],
    initial_owners: dict[str, int], rank_count: int, regions_per_rank: int = 8,
) -> RegionDirectory:
    """Create connected road groups while retaining prepared edge ownership.

    The region count is a soft budget, never an MPI/SUMO instance count. Busy
    junctions and arterial pieces are protected before bounded neighboring
    units are combined. Original host boundaries and disconnected pieces then
    split those units, so the actual number of groups may exceed the budget.
    Every normal edge belongs to exactly one initially homogeneous group.
    """
    import networkx as nx
    import sumolib

    from .partitioning import _build_node_usage, _group_busy_roads, MIN_EDGE_WEIGHT

    validation = RegionDirectory({}, {}, rank_count)
    _integer(regions_per_rank, "regions_per_rank", 1)
    network = sumolib.net.readNet(str(network_file))
    roads = {edge.getID(): edge for edge in network.getEdges()
             if not edge.getID().startswith(":")}
    for edge_id in roads:
        if edge_id not in initial_owners:
            raise ValueError(f"initial owner missing for normal edge: {edge_id}")
        validation._check_rank(initial_owners[edge_id])
    if not roads:
        return validation

    usage: Counter[str] = Counter()
    starts: Counter[str] = Counter()
    for route in full_routes.values():
        usage.update(route)
        if route:
            starts[route[0]] += 1
    endpoints = {
        edge_id: (edge.getFromNode().getID(), edge.getToNode().getID(),
                  max(float(edge.getLength()), 1.0))
        for edge_id, edge in roads.items()
    }
    traffic = _build_node_usage(usage, starts, endpoints)
    graph = nx.Graph()
    for node in network.getNodes():
        node_id = node.getID()
        graph.add_node(node_id, weight=1.0, traffic=traffic.get(node_id, 0.0),
                       pos=node.getCoord())
    for edge_id in sorted(roads):
        edge = roads[edge_id]
        source, target, length = endpoints[edge_id]
        volume = usage[edge_id]
        speed = max(float(edge.getSpeed()), 1.0)
        graph.nodes[source]["weight"] += volume * (1 + length / speed) + starts[edge_id]
        if not graph.has_edge(source, target):
            graph.add_edge(source, target, weight=0.0, traffic=0.0,
                           road_ids=set(), length=length, speed=speed)
        data = graph[source][target]
        data["weight"] += max(volume * (1 + volume / (1800 * max(edge.getLaneNumber(), 1))),
                              MIN_EDGE_WEIGHT)
        data["traffic"] += volume
        data["road_ids"].add(edge_id.lstrip("-").split("#", 1)[0])
        data["length"] = min(data["length"], length)
        data["speed"] = max(data["speed"], speed)

    budget = min(len(graph), rank_count * regions_per_rank)
    coarse = _coarsen_to_budget(_group_busy_roads(graph, budget), budget)
    node_group = {node: group for group, data in coarse.nodes(data=True)
                  for node in data["members"]}
    buckets = defaultdict(list)
    for edge_id, (source, _, _) in endpoints.items():
        buckets[(initial_owners[edge_id], node_group[source])].append(edge_id)

    pieces = []
    for (host, _), edge_ids in sorted(buckets.items()):
        component_graph = nx.Graph()
        component_graph.add_edges_from(endpoints[edge][:2] for edge in edge_ids)
        component_lookup = {node: index
                            for index, component in enumerate(nx.connected_components(component_graph))
                            for node in component}
        connected = defaultdict(list)
        for edge in edge_ids:
            connected[component_lookup[endpoints[edge][0]]].append(edge)
        pieces.extend((host, tuple(sorted(edges))) for edges in connected.values())
    groups, hosts = {}, {}
    for index, (host, edges) in enumerate(sorted(pieces)):
        group = f"region_{index:05d}"
        groups[group] = edges
        hosts[group] = host
    return RegionDirectory(groups, hosts, rank_count)


def coalesce_short_connectors(
    network_file: str | Path, directory: RegionDirectory,
    full_routes: dict[str, list[str]], min_length: float = 15.0,
) -> RegionDirectory:
    """Make tiny connectors and all their normal successors indivisible.

    This initialization-only correction works on edges, so extracting a short
    connector never pulls in a whole existing logical region. A connector's
    shortest lane determines whether its physical boundary needs protection.
    Component ownership favors the original host with the greatest route work;
    ties use the lowest host. Remaining old-group pieces retain their old host.
    Zero disables coalescing, after the epoch and edge coverage checks.
    """
    import networkx as nx
    import sumolib

    threshold = _nonnegative(min_length, "min_length")
    if directory.epoch != 0:
        raise ValueError("short connectors can only be coalesced at initial epoch 0")
    network = sumolib.net.readNet(str(network_file))
    roads = {edge.getID(): edge for edge in network.getEdges()
             if not edge.getID().startswith(":")}
    if set(roads) != set(directory.edge_to_group):
        raise ValueError("network and directory normal-edge coverage must match exactly")
    if not threshold:
        return directory

    lengths, speeds, short = {}, {}, set()
    for edge_id, edge in roads.items():
        lanes = edge.getLanes()
        lane_lengths = [_nonnegative(lane.getLength(), "lane length") for lane in lanes]
        lengths[edge_id] = _nonnegative(edge.getLength(), "edge length")
        lane_speeds = [_nonnegative(lane.getSpeed(), "lane speed") for lane in lanes]
        speeds[edge_id] = max(1.0, _nonnegative(edge.getSpeed(), "edge speed"), *lane_speeds)
        if min(lane_lengths, default=lengths[edge_id]) < threshold:
            short.add(edge_id)
    if not short:
        return directory

    parent = {edge: edge for edge in roads}

    def find(edge):
        root = edge
        while root != parent[root]:
            root = parent[root]
        while edge != root:
            previous = edge
            edge = parent[edge]
            parent[previous] = root
        return root

    for edge_id in sorted(short):
        for successor in roads[edge_id].getOutgoing():
            other = successor.getID()
            if other not in roads:
                continue
            first, second = sorted((find(edge_id), find(other)))
            parent[second] = first
    connector_roots = {find(edge) for edge in short}
    components = defaultdict(list)
    for edge in sorted(roads):
        root = find(edge)
        if root in connector_roots:
            components[root].append(edge)
    component_edges = {edge for members in components.values() for edge in members}

    usage = Counter(edge for route in full_routes.values() for edge in route)
    groups, hosts = {}, {}
    used_ids = set(directory.groups)

    def fresh_id(preferred):
        group = preferred
        while group in used_ids:
            group += "_"
        used_ids.add(group)
        return group

    for index, members in enumerate(sorted(tuple(edges) for edges in components.values())):
        host_work = defaultdict(list)
        for edge in members:
            host_work[directory.owner(edge)].append(
                usage[edge] * (1 + lengths[edge] / speeds[edge])
            )
        work = {host: math.fsum(values) for host, values in host_work.items()}
        host = min(work, key=lambda rank: (-work[rank], rank))
        existing_group = directory.group_for_edge(members[0])
        group = (existing_group if directory.groups[existing_group] == frozenset(members)
                 else fresh_id(f"connector_{index:05d}"))
        groups[group], hosts[group] = members, host

    endpoints = {edge_id: (edge.getFromNode().getID(), edge.getToNode().getID())
                 for edge_id, edge in roads.items()}
    for old_group, members in sorted(directory.groups.items()):
        remaining = sorted(members - component_edges)
        if not remaining:
            continue
        graph = nx.Graph()
        graph.add_edges_from(endpoints[edge] for edge in remaining)
        node_components = {node: index
                           for index, nodes in enumerate(nx.connected_components(graph))
                           for node in nodes}
        pieces = defaultdict(list)
        for edge in remaining:
            pieces[node_components[endpoints[edge][0]]].append(edge)
        for index, piece in enumerate(sorted(tuple(edges) for edges in pieces.values())):
            group = old_group if index == 0 else fresh_id(f"{old_group}__split_{index:05d}")
            groups[group], hosts[group] = piece, directory.hosts[old_group]
    return RegionDirectory(groups, hosts, directory.rank_count)


def plan_region_moves(
    directory: RegionDirectory, rank_states: list[dict], *, max_moves: int = 1,
    max_fraction: float = 0.5, threshold: float = 0.2,
    future_weight: float = 0.5, now=None, min_residence: float = 0,
    group_links: dict[str, dict[str, float]] | None = None,
    communication_weight: float = 0.0,
    minimum_wall_saving_seconds: float | None = None,
) -> list[dict]:
    """Greedily lower predicted stepping imbalance without changing the directory.

    Active work is normalized to each owner's measured native-step duration.
    Future work uses that owner's rate, or the global duration/work rate for an
    idle owner. Elapsed measurements include descheduling; they are not CPU time.
    Measurements are rounded to microseconds before fitting, so sub-resolution
    timer noise cannot manufacture an imbalance. Pending or blocked groups are
    indivisible and unavailable. The per-source budget includes future work.

    Optional affinity scores work improvement / total_work**2 minus weighted
    cut growth / total_link_weight. Every directed link entry is counted once;
    supplying both directions consistently counts both. Self links are checked
    but ignored. Affinity may veto a work improvement, never permit a work loss.
    Omitting links or using a zero communication weight retains old ordering.
    An optional minimum wall saving rejects variance improvements that leave
    the predicted slowest rank unchanged, or cannot pay the controller cost.
    """
    _integer(max_moves, "max_moves")
    fraction = _nonnegative(max_fraction, "max_fraction")
    if fraction > 1:
        raise ValueError("max_fraction must be <= 1")
    threshold = _nonnegative(threshold, "threshold")
    future_weight = _nonnegative(future_weight, "future_weight")
    residence = _nonnegative(min_residence, "min_residence")
    timestamp = None if now is None else _nonnegative(now, "now")
    if residence and timestamp is None:
        raise ValueError("now is required when min_residence is positive")
    communication_weight = _nonnegative(communication_weight, "communication_weight")
    minimum_wall_saving = (None if minimum_wall_saving_seconds is None else
                          _nonnegative(minimum_wall_saving_seconds,"minimum_wall_saving_seconds")*1_000_000)
    incident_links = defaultdict(list)
    link_weights = []
    if group_links is not None:
        if not isinstance(group_links, Mapping):
            raise ValueError("group_links must map groups to weighted neighbors")
        for group, neighbors in group_links.items():
            if group not in directory.groups:
                raise ValueError(f"unknown link group: {group!r}")
            if not isinstance(neighbors, Mapping):
                raise ValueError("group_links must map groups to weighted neighbors")
            for other, raw_weight in neighbors.items():
                if other not in directory.groups:
                    raise ValueError(f"unknown link group: {other!r}")
                weight = _nonnegative(raw_weight, "link weight")
                if group == other or not weight:
                    continue
                link_weights.append(weight)
                incident_links[group].append((other, weight))
                incident_links[other].append((group, weight))
    try:
        total_links = math.fsum(link_weights)
    except OverflowError as error:
        raise ValueError("total link weight must be finite") from error
    affinity_enabled = communication_weight > 0 and total_links > 0

    records = {}
    active_totals = [0.0] * directory.rank_count
    compute_units = [0] * directory.rank_count
    seen = set()
    for state in rank_states:
        rank = state["rank"]
        directory._check_rank(rank)
        if rank in seen:
            raise ValueError(f"duplicate rank report: {rank}")
        seen.add(rank)
        compute_units[rank] = round(_nonnegative(state.get("compute_seconds", 0),
                                             "compute_seconds") * 1_000_000)
        for group, stats in state.get("groups", {}).items():
            if group not in directory.groups or directory.hosts[group] != rank:
                raise ValueError(f"rank {rank} does not own reported group {group!r}")
            active = _nonnegative(stats.get("active_work", 0), "active_work")
            future = _nonnegative(stats.get("future_work", 0), "future_work")
            pending = _integer(stats.get("pending_count", 0), "pending_count")
            records[group] = (rank, active, future, bool(stats.get("blocked", False)) or pending > 0)
            active_totals[rank] += active

    measured = [rank for rank in range(directory.rank_count)
                if active_totals[rank] > 0 and compute_units[rank] > 0]
    mean_rate = (sum(compute_units[rank] for rank in measured)
                 / sum(active_totals[rank] for rank in measured)) if measured else 1.0
    rates = [compute_units[rank] / active_totals[rank]
             if active_totals[rank] > 0 and compute_units[rank] > 0 else mean_rate
             for rank in range(directory.rank_count)]
    loads = [0.0] * directory.rank_count
    costs = {}
    eligible = set()
    for group, (rank, active, future, blocked) in records.items():
        cost = (active + future_weight * future) * rates[rank]
        if not math.isfinite(cost):
            raise ValueError(f"predicted work is not finite for group {group!r}")
        costs[group] = cost
        loads[rank] += cost
        recent = (timestamp is not None and group in directory.last_moved
                  and timestamp - directory.last_moved[group] < residence)
        if not blocked and not recent and cost > 0:
            eligible.add(group)
    total = sum(loads)
    if not total or not max_moves or not fraction:
        return []
    budgets = [load * fraction for load in loads]
    spent = [0.0] * directory.rank_count
    mean_load = total / directory.rank_count
    tolerance = max(1.0, total) * 1e-12
    improvement_tolerance = max(1.0, total * total) * 1e-12
    planned_hosts = dict(directory.hosts)
    moves = []
    while eligible and len(moves) < max_moves:
        best = None
        for group in sorted(eligible):
            source = records[group][0]
            cost = costs[group]
            if spent[source] + cost > budgets[source] + tolerance:
                continue
            for target in range(directory.rank_count):
                if source == target:
                    continue
                gap = loads[source] - loads[target]
                if gap <= threshold * mean_load + tolerance:
                    continue
                improvement = 2 * cost * (gap - cost)
                if improvement <= improvement_tolerance:
                    continue
                if minimum_wall_saving is not None:
                    next_peak=max(load-cost if r==source else load+cost if r==target else load
                                  for r,load in enumerate(loads))
                    if max(loads)-next_peak<=minimum_wall_saving+tolerance:
                        continue
                score = improvement
                if affinity_enabled:
                    cut_delta = math.fsum(
                        weight * ((target != planned_hosts[other])
                                  - (source != planned_hosts[other]))
                        for other, weight in incident_links[group]
                    )
                    score = (improvement / (total * total)
                             - communication_weight * (cut_delta / total_links))
                    if score <= 1e-12:
                        continue
                candidate = (-score, group, source, target)
                if best is None or candidate < best:
                    best = candidate
        if best is None:
            break
        _, group, source, target = best
        cost = costs[group]
        loads[source] -= cost
        loads[target] += cost
        spent[source] += cost
        planned_hosts[group] = target
        eligible.remove(group)
        moves.append({"group": group, "source": source, "target": target})
    return moves
