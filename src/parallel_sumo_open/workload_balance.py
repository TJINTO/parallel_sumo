"""Bounded offline initial placement using estimated native-work profiles.

This module does not run SUMO or MPI. Its objectives are predictions derived from
the supplied profiles and complete-demand links, rather than measured speedups.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from numbers import Real


def _nonnegative_number(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite nonnegative number")
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{label} must be a finite nonnegative number") from error
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{label} must be a finite nonnegative number")
    return result


def _articulation_groups(group_ids, adjacency, hosts):
    """Find articulation vertices in every host's possibly disconnected graph."""
    discovery = {}
    low = {}
    parent = {}
    children = {}
    articulation = set()
    for root in group_ids:
        if root in discovery:
            continue
        parent[root] = None
        children[root] = 0
        discovery[root] = low[root] = len(discovery)
        stack = [(root, iter(adjacency[root]))]
        while stack:
            node, neighbors = stack[-1]
            neighbor = next(neighbors, None)
            if neighbor is None:
                stack.pop()
                ancestor = parent[node]
                if ancestor is None:
                    if children[node] > 1:
                        articulation.add(node)
                else:
                    low[ancestor] = min(low[ancestor], low[node])
                    if parent[ancestor] is not None and low[node] >= discovery[ancestor]:
                        articulation.add(ancestor)
                continue
            if hosts[neighbor] != hosts[node]:
                continue
            if neighbor not in discovery:
                parent[neighbor] = node
                children[neighbor] = 0
                children[node] += 1
                discovery[neighbor] = low[neighbor] = len(discovery)
                stack.append((neighbor, iter(adjacency[neighbor])))
            elif neighbor != parent[node]:
                low[node] = min(low[node], discovery[neighbor])
    return articulation


def _estimate(loads, cut_weight, cut_penalty_seconds):
    window_count = len(loads[0])
    try:
        work = math.fsum(max(rank[window] for rank in loads) for window in range(window_count))
        cut = cut_penalty_seconds * cut_weight
        objective = work + cut
    except OverflowError as error:
        raise ValueError("profile or link totals exceed finite numeric range") from error
    if not all(math.isfinite(value) for value in (work, cut_weight, cut, objective)):
        raise ValueError("profile or link totals exceed finite numeric range")
    return {
        "work_objective_seconds": work,
        "directed_cut_weight": cut_weight,
        "cut_objective_seconds": cut,
        "objective_seconds": objective,
        "peak_seconds_per_rank": [max(rank) for rank in loads],
    }


def balance_work_profiles(
    groups: Mapping[str, Sequence[str]],
    hosts: Mapping[str, int],
    profiles: Mapping[str, Sequence[float]],
    links: Mapping[str, Mapping[str, float]],
    rank_count: int,
    max_moves: int = 64,
    cut_penalty_seconds: float = 0.00015,
) -> tuple[dict[str, int], dict]:
    """Greedily improve an initial host map without changing road groups.

    Each profile contains predicted native wall seconds for the same ordered
    future windows. The work objective is the sum of the largest rank load in
    each window. The total objective adds ``cut_penalty_seconds`` times the sum
    of directed cross-host link weights. Links should describe the complete
    future demand at initialization; reciprocal links each contribute weight.

    At most ``max_moves`` strict improvements are accepted. A group can move
    only to a rank owning a positive-link neighbor in either direction, while
    leaving its source rank nonempty and not increasing that rank's connected
    component count. Equal candidates use sorted group ID then target rank.
    All groups need equally sized, nonempty profiles; unused groups can have
    all-zero profiles. Inputs are never modified. Report values are estimates,
    without a guarantee of observed runtime improvement or model accuracy.
    """
    if isinstance(rank_count, bool) or not isinstance(rank_count, int) or rank_count < 1:
        raise ValueError("rank_count must be a positive integer")
    if isinstance(max_moves, bool) or not isinstance(max_moves, int) or max_moves < 0:
        raise ValueError("max_moves must be a nonnegative integer")
    penalty = _nonnegative_number(cut_penalty_seconds, "cut_penalty_seconds")
    if not isinstance(groups, Mapping) or not groups:
        raise ValueError("groups must be a nonempty mapping")
    if any(not isinstance(group, str) for group in groups):
        raise ValueError("group IDs must be strings")
    group_ids = sorted(groups)
    if not isinstance(hosts, Mapping) or set(hosts) != set(groups):
        raise ValueError("hosts must contain exactly the group IDs")
    owners = {group: hosts[group] for group in group_ids}
    counts = [0] * rank_count
    for group, rank in owners.items():
        if isinstance(rank, bool) or not isinstance(rank, int) or not 0 <= rank < rank_count:
            raise ValueError(f"invalid host rank for group {group}")
        counts[rank] += 1
    if not all(counts):
        raise ValueError("hosts must give every rank at least one group")
    if not isinstance(profiles, Mapping) or set(profiles) != set(groups):
        raise ValueError("profiles must contain exactly the group IDs")
    vectors = {}
    window_count = None
    for group in group_ids:
        profile = profiles[group]
        if not isinstance(profile, Sequence) or isinstance(profile, (str, bytes)) or not profile:
            raise ValueError(f"profile for group {group} must be a nonempty sequence")
        if window_count is None:
            window_count = len(profile)
        if len(profile) != window_count:
            raise ValueError("profile lengths must match")
        vectors[group] = [_nonnegative_number(value, f"profile for group {group}") for value in profile]

    if not isinstance(links, Mapping):
        raise ValueError("links must be a mapping")
    if any(group not in groups for group in links):
        raise ValueError("unknown link source")
    incident = {group: {} for group in group_ids}
    cross_weights = []
    for group in sorted(links):
        if group not in groups or not isinstance(links[group], Mapping):
            raise ValueError(f"invalid link source {group}")
        if any(neighbor not in groups for neighbor in links[group]):
            raise ValueError(f"unknown link endpoint from {group}")
        for neighbor in sorted(links[group]):
            weight = _nonnegative_number(links[group][neighbor], f"link {group} -> {neighbor}")
            if group == neighbor or weight == 0.0:
                continue
            incident[group][neighbor] = incident[group].get(neighbor, 0.0) + weight
            incident[neighbor][group] = incident[neighbor].get(group, 0.0) + weight
            if owners[group] != owners[neighbor]:
                cross_weights.append(weight)
    try:
        cut_weight = math.fsum(cross_weights)
    except OverflowError as error:
        raise ValueError("link totals exceed finite numeric range") from error
    adjacency = {group: tuple(sorted(neighbors)) for group, neighbors in incident.items()}
    loads = [[0.0] * window_count for _ in range(rank_count)]
    for group in group_ids:
        rank_load = loads[owners[group]]
        for window, value in enumerate(vectors[group]):
            rank_load[window] += value
    before = _estimate(loads, cut_weight, penalty)
    current = before
    accepted = []

    for _ in range(max_moves):
        articulation = _articulation_groups(group_ids, adjacency, owners)
        # Only the source decreases. The destination's old load is dominated
        # by its new load, so the top two ranks per window suffice to recover
        # the largest other load for every source without scanning all ranks
        # for every candidate.
        other_peaks = [[0.0] * window_count for _ in range(rank_count)]
        for window in range(window_count):
            first_rank = max(range(rank_count), key=lambda rank: loads[rank][window])
            first = loads[first_rank][window]
            second = max((loads[rank][window] for rank in range(rank_count) if rank != first_rank), default=0.0)
            for rank in range(rank_count):
                other_peaks[rank][window] = second if rank == first_rank else first
        objective = current["objective_seconds"]
        tolerance = abs(objective) * 1e-12
        best = None
        best_objective = objective
        for group in group_ids:
            source = owners[group]
            if counts[source] <= 1 or group in articulation:
                continue
            weights_by_rank = [0.0] * rank_count
            for neighbor, weight in incident[group].items():
                weights_by_rank[owners[neighbor]] += weight
            targets = sorted({owners[neighbor] for neighbor in adjacency[group]} - {source})
            vector = vectors[group]
            source_load = loads[source]
            others = other_peaks[source]
            for target in targets:
                target_load = loads[target]
                candidate_work = math.fsum(
                    max(source_load[window] - value, target_load[window] + value, others[window])
                    for window, value in enumerate(vector)
                )
                candidate_cut = max(0.0, cut_weight + weights_by_rank[source] - weights_by_rank[target])
                candidate_objective = candidate_work + penalty * candidate_cut
                if objective - candidate_objective <= tolerance:
                    continue
                if best is None or candidate_objective < best_objective:
                    best = (group, source, target, candidate_cut)
                    best_objective = candidate_objective
        if best is None:
            break
        group, source, target, cut_weight = best
        for window, value in enumerate(vectors[group]):
            loads[source][window] = max(0.0, loads[source][window] - value)
            loads[target][window] += value
        owners[group] = target
        counts[source] -= 1
        counts[target] += 1
        current = _estimate(loads, cut_weight, penalty)
        accepted.append({
            "group_id": group,
            "source_rank": source,
            "target_rank": target,
            "gain_seconds": objective - current["objective_seconds"],
            "before_objective_seconds": objective,
            "after_objective_seconds": current["objective_seconds"],
        })

    return owners, {
        "estimated": True,
        "objective": "sum_window_max_rank_native_seconds_plus_directed_cut_penalty",
        "rank_count": rank_count,
        "window_count": window_count,
        "max_moves": max_moves,
        "cut_penalty_seconds": penalty,
        "before": before,
        "after": current,
        "accepted_moves": accepted,
    }
