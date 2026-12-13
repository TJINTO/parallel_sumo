from copy import deepcopy
import math
import random

import pytest

from parallel_sumo_open.workload_balance import balance_work_profiles


def _three_groups():
    return (
        {"a": ["edge-a"], "b": ["edge-b"], "c": ["edge-c"]},
        {"a": 0, "b": 0, "c": 1},
        {"a": [6.0], "b": [4.0], "c": [1.0]},
        {"a": {"b": 100.0, "c": 1.0}, "b": {"a": 70.0}, "c": {"a": 2.0}},
    )


def test_move_updates_both_rank_loads_and_all_directed_cut_weights():
    groups, hosts, profiles, links = _three_groups()

    result, report = balance_work_profiles(groups, hosts, profiles, links, 2)

    assert result == {"a": 1, "b": 0, "c": 1}
    assert report["before"]["work_objective_seconds"] == 10.0
    assert report["after"]["work_objective_seconds"] == 7.0
    assert report["before"]["peak_seconds_per_rank"] == [10.0, 1.0]
    assert report["after"]["peak_seconds_per_rank"] == [4.0, 7.0]
    assert report["before"]["directed_cut_weight"] == 3.0
    assert report["after"]["directed_cut_weight"] == 170.0
    assert report["after"]["cut_objective_seconds"] == pytest.approx(170.0 * 0.00015)
    assert report["after"]["objective_seconds"] == pytest.approx(7.0255)
    assert report["accepted_moves"][0]["gain_seconds"] == pytest.approx(2.97495)
    assert report["estimated"] is True


def test_uses_each_future_window_peak_rather_than_aggregate_rank_work():
    groups, hosts, _, links = _three_groups()
    profiles = {"a": [8.0, 0.0], "b": [0.0, 8.0], "c": [0.0, 0.0]}

    result, report = balance_work_profiles(
        groups, hosts, profiles, links, 2, cut_penalty_seconds=0.0
    )

    assert result == hosts
    assert report["before"]["work_objective_seconds"] == 16.0
    assert report["after"]["work_objective_seconds"] == 16.0
    assert report["accepted_moves"] == []


def test_cut_increase_can_be_accepted_when_total_objective_improves():
    groups, hosts, profiles, links = _three_groups()

    result, report = balance_work_profiles(
        groups, hosts, profiles, links, 2, cut_penalty_seconds=0.001
    )

    assert result["a"] == 1
    assert report["after"]["directed_cut_weight"] > report["before"]["directed_cut_weight"]
    assert report["after"]["objective_seconds"] < report["before"]["objective_seconds"]


def test_busy_cut_can_outweigh_a_work_improvement():
    groups, hosts, profiles, links = _three_groups()

    result, report = balance_work_profiles(
        groups, hosts, profiles, links, 2, cut_penalty_seconds=1.0
    )

    assert result == hosts
    assert report["accepted_moves"] == []


def test_does_not_move_an_articulation_group():
    groups = {group: [group] for group in ("left", "middle", "right", "target")}
    hosts = {"left": 0, "middle": 0, "right": 0, "target": 1}
    profiles = {"left": [1], "middle": [8], "right": [1], "target": [0]}
    links = {"left": {"middle": 1}, "middle": {"right": 1, "target": 1}}

    result, report = balance_work_profiles(
        groups, hosts, profiles, links, 2, cut_penalty_seconds=0.0
    )

    assert result == hosts
    assert report["accepted_moves"] == []


def test_allows_removing_a_component_from_an_already_disconnected_rank():
    groups = {group: [group] for group in ("a", "b", "c", "target")}
    hosts = {"a": 0, "b": 0, "c": 0, "target": 1}
    profiles = {"a": [6], "b": [2], "c": [2], "target": [0]}
    links = {"a": {"target": 1}, "b": {"c": 1}}

    result, report = balance_work_profiles(
        groups, hosts, profiles, links, 2, cut_penalty_seconds=0.0
    )

    assert result["a"] == 1
    assert report["after"]["work_objective_seconds"] == 6.0


def test_recomputes_articulation_groups_after_each_accepted_move():
    groups = {group: [group] for group in ("a", "b", "c", "target")}
    hosts = {"a": 0, "b": 0, "c": 0, "target": 1}
    profiles = {"a": [3], "b": [2], "c": [5], "target": [0]}
    links = {"a": {"b": 1, "target": 1}, "b": {"c": 1, "target": 1}}

    result, report = balance_work_profiles(
        groups, hosts, profiles, links, 2, cut_penalty_seconds=0.0
    )

    assert result == {"a": 1, "b": 1, "c": 0, "target": 1}
    assert [move["group_id"] for move in report["accepted_moves"]] == ["a", "b"]
    assert report["after"]["work_objective_seconds"] == 5.0


def test_never_empties_a_rank_even_when_eliminating_cut_is_profitable():
    groups = {"a": ["a"], "b": ["b"]}
    hosts = {"a": 0, "b": 1}

    result, report = balance_work_profiles(
        groups, hosts, {"a": [10], "b": [1]}, {"a": {"b": 100}}, 2,
        cut_penalty_seconds=1.0,
    )

    assert result == hosts
    assert report["accepted_moves"] == []


def test_target_requires_a_positive_link_in_either_direction():
    groups, hosts, profiles, _ = _three_groups()
    links = {"a": {"b": 100, "c": 0}}

    result, _ = balance_work_profiles(
        groups, hosts, profiles, links, 2, cut_penalty_seconds=0.0
    )

    assert result == hosts
    links = {"a": {"b": 100}, "c": {"a": 1}}
    result, _ = balance_work_profiles(
        groups, hosts, profiles, links, 2, cut_penalty_seconds=0.0
    )
    assert result["a"] == 1


def test_ties_are_deterministic_and_move_budget_is_respected():
    groups = {"b": ["b"], "c": ["c"], "a": ["a"]}
    hosts = {"b": 0, "c": 1, "a": 0}
    profiles = {"b": [4], "c": [1], "a": [4]}
    links = {"b": {"c": 1}, "a": {"b": 1, "c": 1}}

    result, report = balance_work_profiles(
        groups, hosts, profiles, links, 2, max_moves=1, cut_penalty_seconds=0.0
    )
    reversed_result, reversed_report = balance_work_profiles(
        dict(reversed(list(groups.items()))), dict(reversed(list(hosts.items()))),
        dict(reversed(list(profiles.items()))), dict(reversed(list(links.items()))),
        2, max_moves=1, cut_penalty_seconds=0.0,
    )

    assert result["a"] == 1
    assert len(report["accepted_moves"]) == 1
    assert reversed_result == result
    assert reversed_report == report


def test_zero_move_budget_reports_initial_estimates_without_mutating_inputs():
    inputs = _three_groups()
    original = deepcopy(inputs)

    result, report = balance_work_profiles(*inputs, 2, max_moves=0)

    assert inputs == original
    assert result == inputs[1]
    assert result is not inputs[1]
    assert report["before"] == report["after"]
    assert report["accepted_moves"] == []


def test_optimization_does_not_mutate_any_input():
    inputs = _three_groups()
    original = deepcopy(inputs)

    balance_work_profiles(*inputs, 2)

    assert inputs == original


def test_accepts_all_zero_profiles_and_a_single_rank():
    result, report = balance_work_profiles(
        {"a": ["a"], "b": ["b"]}, {"a": 0, "b": 0},
        {"a": [0, 0], "b": [0, 0]}, {}, 1,
    )

    assert result == {"a": 0, "b": 0}
    assert report["before"]["objective_seconds"] == 0.0
    assert report["after"]["peak_seconds_per_rank"] == [0.0]


def test_rejects_improvements_below_relative_tolerance():
    result, report = balance_work_profiles(
        {"a": ["a"], "b": ["b"], "c": ["c"]},
        {"a": 0, "b": 0, "c": 1},
        {"a": [1e-13], "b": [1.0], "c": [0.0]},
        {"a": {"b": 1, "c": 1}}, 2, cut_penalty_seconds=0.0,
    )

    assert result["a"] == 0
    assert report["accepted_moves"] == []


def test_matches_brute_force_greedy_objective_and_graph_constraints():
    generator = random.Random(1701)
    group_ids = list("abcdefghi")
    groups = {group: [group] for group in group_ids}

    def objective(hosts, profiles, links, penalty):
        work = sum(max(sum(profiles[group][window] for group in group_ids if hosts[group] == rank)
                       for rank in range(3)) for window in range(4))
        cut = sum(weight for group, neighbors in links.items() for neighbor, weight in neighbors.items()
                  if hosts[group] != hosts[neighbor])
        return work + penalty * cut

    def components(hosts, rank, adjacency):
        remaining = {group for group in group_ids if hosts[group] == rank}
        count = 0
        while remaining:
            count += 1
            frontier = [remaining.pop()]
            while frontier:
                for neighbor in adjacency[frontier.pop()] & remaining:
                    remaining.remove(neighbor)
                    frontier.append(neighbor)
        return count

    for _ in range(40):
        initial = {group: index % 3 for index, group in enumerate(group_ids)}
        profiles = {group: [generator.randrange(9) for _ in range(4)] for group in group_ids}
        links = {group: {neighbor: generator.randrange(5) for neighbor in group_ids
                         if neighbor != group and generator.random() < 0.25} for group in group_ids}
        adjacency = {group: set() for group in group_ids}
        for group, neighbors in links.items():
            for neighbor, weight in neighbors.items():
                if weight:
                    adjacency[group].add(neighbor)
                    adjacency[neighbor].add(group)
        penalty = generator.choice([0.0, 0.15, 1.0])
        expected = initial.copy()
        expected_moves = []
        for _ in range(4):
            best_hosts = None
            current_cost = objective(expected, profiles, links, penalty)
            best_cost = current_cost
            for group in group_ids:
                source = expected[group]
                if list(expected.values()).count(source) == 1:
                    continue
                for target in sorted({expected[neighbor] for neighbor in adjacency[group]} - {source}):
                    candidate = dict(expected, **{group: target})
                    if components(candidate, source, adjacency) > components(expected, source, adjacency):
                        continue
                    cost = objective(candidate, profiles, links, penalty)
                    if current_cost - cost > abs(current_cost) * 1e-12 and cost < best_cost:
                        best_hosts, best_cost, best_group = candidate, cost, group
            if best_hosts is None:
                break
            expected = best_hosts
            expected_moves.append(best_group)

        result, report = balance_work_profiles(
            groups, initial, profiles, links, 3, max_moves=4, cut_penalty_seconds=penalty
        )

        assert result == expected
        assert [move["group_id"] for move in report["accepted_moves"]] == expected_moves
        assert report["after"]["objective_seconds"] == pytest.approx(objective(result, profiles, links, penalty))
        assert all(move["gain_seconds"] > 0 for move in report["accepted_moves"])


@pytest.mark.parametrize("invalid", [-1, math.inf, math.nan, True, "not-a-number"])
def test_rejects_invalid_profile_values(invalid):
    groups, hosts, profiles, links = _three_groups()
    profiles["a"] = [invalid]

    with pytest.raises(ValueError, match="profile"):
        balance_work_profiles(groups, hosts, profiles, links, 2)


@pytest.mark.parametrize("invalid", [-1, math.inf, math.nan, True, "not-a-number"])
def test_rejects_invalid_link_weights(invalid):
    groups, hosts, profiles, links = _three_groups()
    links["a"]["b"] = invalid

    with pytest.raises(ValueError, match="link"):
        balance_work_profiles(groups, hosts, profiles, links, 2)


@pytest.mark.parametrize("links", [
    {"unknown": {"a": 1}}, {"a": {"unknown": 1}},
    {"a": {"b": 1}, 5: {"a": 1}}, {"a": {"b": 1, 5: 1}},
])
def test_rejects_unknown_link_endpoints(links):
    groups, hosts, profiles, _ = _three_groups()

    with pytest.raises(ValueError, match="link"):
        balance_work_profiles(groups, hosts, profiles, links, 2)


@pytest.mark.parametrize("profiles", [
    {"a": [], "b": [], "c": []},
    {"a": [1, 2], "b": [1], "c": [1]},
    {"a": [1], "b": [1]},
    {"a": [1], "b": [1], "c": [1], "unknown": [1]},
])
def test_rejects_missing_or_inconsistent_profiles(profiles):
    groups, hosts, _, links = _three_groups()

    with pytest.raises(ValueError, match="profile"):
        balance_work_profiles(groups, hosts, profiles, links, 2)


@pytest.mark.parametrize("hosts", [
    {"a": 0, "b": 0},
    {"a": 0, "b": 0, "c": 1, "unknown": 1},
    {"a": 0, "b": 0, "c": 2},
    {"a": 0, "b": 0, "c": -1},
    {"a": 0, "b": 0, "c": 0},
    {"a": 0, "b": 0, "c": True},
    {"a": 0, "b": 0, "c": 1.0},
])
def test_rejects_invalid_hosts_or_empty_ranks(hosts):
    groups, _, profiles, links = _three_groups()

    with pytest.raises(ValueError, match="host"):
        balance_work_profiles(groups, hosts, profiles, links, 2)


@pytest.mark.parametrize("keyword,value", [
    ("rank_count", 0), ("rank_count", True), ("rank_count", 1.5),
    ("max_moves", -1), ("max_moves", True), ("max_moves", 1.5),
    ("cut_penalty_seconds", -1), ("cut_penalty_seconds", math.inf),
    ("cut_penalty_seconds", math.nan),
])
def test_rejects_invalid_configuration(keyword, value):
    inputs = _three_groups()
    options = {"rank_count": 2, keyword: value}

    with pytest.raises(ValueError, match=keyword):
        balance_work_profiles(*inputs, **options)


def test_rejects_an_empty_group_collection():
    with pytest.raises(ValueError, match="group"):
        balance_work_profiles({}, {}, {}, {}, 1)
