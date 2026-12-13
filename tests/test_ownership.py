import pytest

from parallel_sumo_open.ownership import RegionDirectory, region_transfer_id


def directory():
    return RegionDirectory(
        {"west": ["a", "b"], "middle": ["c"], "east": ["d", "e"]},
        {"west": 0, "middle": 0, "east": 1},
        rank_count=8,
    )


def test_directory_normalizes_edge_groups_and_retains_rank_count():
    regions = directory()
    assert regions.groups == {
        "west": frozenset({"a", "b"}), "middle": frozenset({"c"}),
        "east": frozenset({"d", "e"}),
    }
    assert regions.edge_to_group == {"a": "west", "b": "west", "c": "middle",
                                     "d": "east", "e": "east"}
    assert regions.group_for_edge("b") == "west"
    assert regions.rank_count == 8
    assert regions.epoch == 0


@pytest.mark.parametrize("groups, hosts, ranks", [
    ({"a": ["edge"], "b": ["edge"]}, {"a": 0, "b": 1}, 2),
    ({1: ["edge"]}, {1: 0}, 2),
    ({"a": []}, {"a": 0}, 2),
    ({"a": ["edge"]}, {}, 2),
    ({"a": ["edge"]}, {"a": 2}, 2),
    ({"a": ["edge"]}, {"a": 0}, 0),
])
def test_directory_rejects_invalid_groups_and_hosts(groups, hosts, ranks):
    with pytest.raises(ValueError):
        RegionDirectory(groups, hosts, ranks)


def test_preview_and_commit_are_atomic_and_epoch_checked():
    regions = directory()
    original = dict(regions.hosts)
    first = {"group": "west", "source": 0, "target": 2}
    preview = regions.preview([first], expected_epoch=0)
    assert preview == {"west": 2, "middle": 0, "east": 1}
    assert regions.hosts == original
    assert regions.epoch == 0

    failures = [
        [first, {"group": "middle", "source": 1, "target": 2}],
        [first, {"group": "missing", "source": 0, "target": 1}],
        [first, {"group": "west", "source": 0, "target": 3}],
        [{"group": "west", "source": 0, "target": 8}],
        [{"group": "west", "source": 0, "target": 0}],
    ]
    for moves in failures:
        with pytest.raises(ValueError):
            regions.commit(moves, expected_epoch=0, now=5)
        assert regions.hosts == original
        assert regions.epoch == 0
        assert regions.last_moved == {}

    assert regions.commit([first], expected_epoch=0, now=5) == 1
    assert regions.owner("a") == 2
    assert regions.last_moved == {"west": 5}
    with pytest.raises(ValueError, match="epoch"):
        regions.commit([{"group": "west", "source": 2, "target": 3}], 0)
    with pytest.raises(ValueError, match="epoch"):
        regions.preview([], expected_epoch=0)
    assert regions.hosts == preview
    assert regions.epoch == 1
    assert regions.rank_count == 8


def test_local_maximal_runs_follow_hosts_and_handle_loops():
    regions = directory()
    route = ["a", "b", "c", "a", "d", "e", "d", "c"]
    assert regions.run_end(route, 0) == 4
    assert regions.run_end(route, 2, rank=0) == 4
    assert regions.run_end(route, 4) == 7
    assert regions.run_end(route, 7) == 8
    assert regions.run_end(route, 8) == 8
    assert regions.run_end(route, 4, rank=0) == 4
    prospective = regions.preview([{"group": "east", "source": 1, "target": 0}])
    assert regions.run_end(route, 0, hosts=prospective) == len(route)
    assert regions.run_end(route, 0) == 4
    with pytest.raises(ValueError):
        regions.run_end(route, -1)


def test_future_departures_and_inflow_use_latest_owner_after_repeated_moves():
    regions = directory()
    route = ["a", "c", "a", "d"]
    regions.commit([{"group": "west", "source": 0, "target": 3}], 0)
    assert regions.owner(route[0]) == 3
    assert regions.owner(route[2]) == 3
    assert regions.run_end(route, 0) == 1
    regions.commit([{"group": "west", "source": 3, "target": 1}], 1)
    assert regions.owner(route[0]) == regions.owner(route[2]) == 1
    assert regions.run_end(route, 2) == 4
    regions.commit([{"group": "west", "source": 1, "target": 0}], 2)
    assert regions.run_end(route, 0) == 3
    assert regions.owner("a", hosts={"west": 6}) == 6
    assert regions.rank_count == 8


def test_region_transfer_id_distinguishes_epochs_and_loop_positions():
    first = region_transfer_id("car", 4, 0, 1, 2)
    assert first == region_transfer_id("car", 4, 0, 1, 2)
    assert first != region_transfer_id("car", 4, 0, 1, 3)
    assert first != region_transfer_id("car", 6, 0, 1, 2)
    assert first != region_transfer_id("car", 4, 1, 0, 2)


def group_state(active=0, future=0, *, pending=0, blocked=False):
    return {"active_work": active, "future_work": future,
            "pending_count": pending, "blocked": blocked}


def test_planner_moves_a_future_only_hotspot_and_is_pure():
    from parallel_sumo_open.ownership import plan_region_moves

    regions = RegionDirectory({"a": ["a"], "b": ["b"]}, {"a": 0, "b": 0}, 8)
    states = [{"rank": 0, "compute_seconds": 0,
               "groups": {"a": group_state(future=100), "b": group_state(future=100)}}]
    expected = [{"group": "a", "source": 0, "target": 1}]
    assert plan_region_moves(regions, states) == expected
    assert plan_region_moves(regions, list(reversed(states))) == expected
    assert regions.hosts == {"a": 0, "b": 0}
    assert regions.epoch == 0
    assert regions.rank_count == 8


def test_planner_normalizes_active_work_with_measured_cpu():
    from parallel_sumo_open.ownership import plan_region_moves

    regions = RegionDirectory({gid: [gid] for gid in "abc"},
                              {"a": 0, "b": 0, "c": 1}, 2)
    states = [
        {"rank": 0, "compute_seconds": 40,
         "groups": {"a": group_state(1), "b": group_state(1)}},
        {"rank": 1, "compute_seconds": 1, "groups": {"c": group_state(20)}},
    ]
    assert plan_region_moves(regions, states) == [{"group": "a", "source": 0, "target": 1}]


def test_planner_uses_global_cpu_rate_for_future_only_rank():
    from parallel_sumo_open.ownership import plan_region_moves

    regions = RegionDirectory({gid: [gid] for gid in "abc"},
                              {"a": 0, "b": 0, "c": 1}, 2)
    states = [
        {"rank": 0, "compute_seconds": 0,
         "groups": {"a": group_state(future=40), "b": group_state(future=40)}},
        {"rank": 1, "compute_seconds": 100, "groups": {"c": group_state(1)}},
    ]
    assert plan_region_moves(regions, states) == [{"group": "a", "source": 0, "target": 1}]


def test_planner_blocks_pending_groups_and_respects_predicted_work_budget():
    from parallel_sumo_open.ownership import plan_region_moves

    regions = RegionDirectory({gid: [gid] for gid in "abc"},
                              {"a": 0, "b": 0, "c": 0}, 2)
    states = [{"rank": 0, "compute_seconds": 0,
               "groups": {"a": group_state(future=80),
                          "b": group_state(future=10, blocked=True),
                          "c": group_state(future=10, pending=1)}}]
    assert plan_region_moves(regions, states) == []
    states[0]["groups"]["b"]["blocked"] = False
    assert plan_region_moves(regions, states) == [{"group": "b", "source": 0, "target": 1}]
    assert plan_region_moves(regions, states, max_fraction=0.05) == []


def test_planner_multi_move_budget_and_stable_ties():
    from parallel_sumo_open.ownership import plan_region_moves

    regions = RegionDirectory({gid: [gid] for gid in "abcd"},
                              {gid: 0 for gid in "abcd"}, 4)
    stats = {gid: group_state(10) for gid in "dcba"}
    states = [{"rank": 0, "compute_seconds": 40, "groups": stats}]
    assert plan_region_moves(regions, states, max_moves=8, max_fraction=0.5) == [
        {"group": "a", "source": 0, "target": 1},
        {"group": "b", "source": 0, "target": 2},
    ]
    assert plan_region_moves(regions, states, max_moves=0) == []
    assert plan_region_moves(regions, states, max_fraction=0) == []
    assert plan_region_moves(regions, states, threshold=5) == []


def test_planner_honors_residence_after_commit_and_prevents_ping_pong():
    from parallel_sumo_open.ownership import plan_region_moves

    regions = RegionDirectory({gid: [gid] for gid in "abc"},
                              {"a": 0, "b": 0, "c": 1}, 2)
    regions.commit([{"group": "a", "source": 0, "target": 1}], 0, now=100)
    states = [
        {"rank": 0, "compute_seconds": 1, "groups": {"b": group_state(1)}},
        {"rank": 1, "compute_seconds": 100,
         "groups": {"a": group_state(5), "c": group_state(5, blocked=True)}},
    ]
    assert plan_region_moves(regions, states, now=101, min_residence=10) == []
    assert plan_region_moves(regions, states, now=110, min_residence=10) == [
        {"group": "a", "source": 1, "target": 0}]


def test_planner_quantizes_negligible_cpu_noise():
    from parallel_sumo_open.ownership import plan_region_moves

    regions = RegionDirectory({gid: [gid] for gid in "abcd"},
                              {"a": 0, "b": 0, "c": 1, "d": 1}, 2)
    states = [
        {"rank": 0, "compute_seconds": 1e-10,
         "groups": {"a": group_state(10), "b": group_state(10)}},
        {"rank": 1, "compute_seconds": 1e-12,
         "groups": {"c": group_state(10), "d": group_state(10)}},
    ]
    assert plan_region_moves(regions, states) == []


def test_planner_affinity_preserves_a_high_flow_neighbor_on_the_source():
    from parallel_sumo_open.ownership import plan_region_moves

    regions = RegionDirectory({gid: [gid] for gid in "abn"},
                              {gid: 0 for gid in "abn"}, 2)
    states = [{"rank": 0, "compute_seconds": 100,
               "groups": {"a": group_state(10), "b": group_state(10),
                          "n": group_state(80, blocked=True)}}]
    assert plan_region_moves(regions, states) == [{"group": "a", "source": 0, "target": 1}]
    assert plan_region_moves(regions, states, group_links={"a": {"n": 100}},
                             communication_weight=0.2) == [
        {"group": "b", "source": 0, "target": 1}]


def test_planner_affinity_rejects_a_cut_addition_larger_than_cpu_benefit():
    from parallel_sumo_open.ownership import plan_region_moves

    regions = RegionDirectory({gid: [gid] for gid in "ab"}, {"a": 0, "b": 0}, 2)
    states = [{"rank": 0, "compute_seconds": 100,
               "groups": {"a": group_state(10), "b": group_state(90, blocked=True)}}]
    links = {"a": {"b": 100}}
    expected = [{"group": "a", "source": 0, "target": 1}]
    assert plan_region_moves(regions, states, group_links=links) == expected
    assert plan_region_moves(regions, states, group_links=links,
                             communication_weight=0.2) == []
    assert plan_region_moves(regions, states, group_links={"a": {"b": 100}, "b": {"a": 100}},
                             communication_weight=0.2) == []
    assert regions.hosts == {"a": 0, "b": 0}
    assert links == {"a": {"b": 100}}


def test_planner_affinity_can_choose_colocation_over_a_lower_load_target():
    from parallel_sumo_open.ownership import plan_region_moves

    regions = RegionDirectory({gid: [gid] for gid in "abcd"},
                              {"a": 0, "b": 0, "c": 1, "d": 2}, 3)
    states = [
        {"rank": 0, "compute_seconds": 100,
         "groups": {"a": group_state(10), "b": group_state(90, blocked=True)}},
        {"rank": 1, "compute_seconds": 0, "groups": {"c": group_state(blocked=True)}},
        {"rank": 2, "compute_seconds": 20, "groups": {"d": group_state(20, blocked=True)}},
    ]
    assert plan_region_moves(regions, states) == [{"group": "a", "source": 0, "target": 1}]
    assert plan_region_moves(regions, states, group_links={"a": {"d": 100}},
                             communication_weight=0.1) == [
        {"group": "a", "source": 0, "target": 2}]


def test_planner_affinity_never_allows_cpu_imbalance_to_increase():
    from parallel_sumo_open.ownership import plan_region_moves

    regions = RegionDirectory({gid: [gid] for gid in "abcd"},
                              {"a": 0, "b": 0, "c": 1, "d": 1}, 2)
    states = [
        {"rank": 0, "compute_seconds": 20,
         "groups": {"a": group_state(10), "b": group_state(10, blocked=True)}},
        {"rank": 1, "compute_seconds": 20,
         "groups": {"c": group_state(10, blocked=True), "d": group_state(10, blocked=True)}},
    ]
    assert plan_region_moves(regions, states, group_links={"a": {"c": 100}},
                             communication_weight=1_000_000, threshold=0) == []


def test_planner_affinity_scores_later_moves_against_previewed_hosts():
    from parallel_sumo_open.ownership import plan_region_moves

    regions = RegionDirectory({gid: [gid] for gid in "abcp"},
                              {"a": 0, "b": 0, "c": 0, "p": 1}, 3)
    states = [
        {"rank": 0, "compute_seconds": 40,
         "groups": {"a": group_state(10), "b": group_state(10),
                    "c": group_state(20, blocked=True)}},
        {"rank": 1, "compute_seconds": 0, "groups": {"p": group_state(blocked=True)}},
    ]
    assert plan_region_moves(regions, states, max_moves=2,
                             group_links={"a": {"p": 1000}, "b": {"a": 100}},
                             communication_weight=2) == [
        {"group": "a", "source": 0, "target": 1},
        {"group": "b", "source": 0, "target": 1},
    ]
    assert regions.hosts == {"a": 0, "b": 0, "c": 0, "p": 1}


def test_planner_affinity_defaults_preserve_stable_ties_and_ignore_self_links():
    from parallel_sumo_open.ownership import plan_region_moves

    regions = RegionDirectory({gid: [gid] for gid in "ab"}, {"a": 0, "b": 0}, 3)
    states = [{"rank": 0, "compute_seconds": 20,
               "groups": {"a": group_state(10), "b": group_state(10)}}]
    expected = [{"group": "a", "source": 0, "target": 1}]
    assert plan_region_moves(regions, states, group_links=None, communication_weight=10) == expected
    assert plan_region_moves(regions, states, group_links={"a": {"b": 100}},
                             communication_weight=0) == expected
    assert plan_region_moves(regions, states, group_links={"a": {"a": 100}},
                             communication_weight=10) == expected


@pytest.mark.parametrize("links, weight", [
    ({"missing": {"a": 1}}, 0),
    ({"a": {"missing": 1}}, 0),
    ({"a": {"b": -1}}, 0),
    ({"a": {"b": float("nan")}}, 1),
    ({"a": {"b": float("inf")}}, 1),
    ({"a": {"a": float("nan")}}, 1),
    ({}, -1),
    ({}, float("inf")),
])
def test_planner_affinity_validates_link_endpoints_and_weights(links, weight):
    from parallel_sumo_open.ownership import plan_region_moves

    regions = RegionDirectory({gid: [gid] for gid in "ab"}, {"a": 0, "b": 0}, 2)
    with pytest.raises(ValueError):
        plan_region_moves(regions, [], group_links=links, communication_weight=weight)


@pytest.mark.parametrize("states", [
    [{"rank": 1, "compute_seconds": 1, "groups": {"a": group_state(1)}}],
    [{"rank": 0, "compute_seconds": float("nan"), "groups": {}}],
    [{"rank": 0, "compute_seconds": 1, "groups": {"a": group_state(-1)}}],
    [{"rank": 2, "compute_seconds": 1, "groups": {}}],
    [{"rank": 0, "groups": {}}, {"rank": 0, "groups": {}}],
])
def test_planner_rejects_invalid_rank_reports(states):
    from parallel_sumo_open.ownership import plan_region_moves

    regions = RegionDirectory({"a": ["edge"]}, {"a": 0}, 2)
    with pytest.raises(ValueError):
        plan_region_moves(regions, states)


def write_network(tmp_path, roads):
    """A real, tiny SUMO network; no SUMO process or netconvert is needed."""
    from xml.etree.ElementTree import Element, SubElement, ElementTree

    root = Element("net", version="1.20")
    node_ids = sorted({node for _, source, target in roads for node in (source, target)})
    positions = {node: (index * 100, 0) for index, node in enumerate(node_ids)}
    for edge_id, source, target in roads:
        edge = SubElement(root, "edge", id=edge_id, **{"from": source, "to": target,
                                                      "priority": "1"})
        SubElement(edge, "lane", id=edge_id + "_0", index="0", speed="20", length="100",
                   shape=" ".join(f"{positions[node][0]},{positions[node][1]}"
                                  for node in (source, target)))
    for node in node_ids:
        SubElement(root, "junction", id=node, type="priority", x=str(positions[node][0]),
                   y="0", incLanes="", intLanes="", shape="0,0 1,0 1,1")
    path = tmp_path / "small.net.xml"
    ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
    return path


def test_builder_covers_normal_edges_once_and_preserves_all_eight_initial_owners(tmp_path):
    from parallel_sumo_open.ownership import build_region_directory

    roads = [(edge_id, f"n{i:03d}", f"n{i+1:03d}")
             for i in range(80) for edge_id in (f"road{i}",)]
    roads += [(f"-road{i}", f"n{i+1:03d}", f"n{i:03d}") for i in range(80)]
    path = write_network(tmp_path, roads)
    initial = {edge: int(edge.lstrip("-").removeprefix("road")) // 10
               for edge, _, _ in roads}
    routes = {"out": [f"road{i}" for i in range(80)],
              "back": [f"-road{i}" for i in reversed(range(80))]}
    regions = build_region_directory(path, routes, initial, rank_count=8)
    again = build_region_directory(path, routes, initial, rank_count=8)
    assert regions.rank_count == 8
    assert regions.epoch == 0
    assert regions.groups == again.groups
    assert regions.hosts == again.hosts
    assert set(regions.edge_to_group) == set(initial)
    assert sum(map(len, regions.groups.values())) == len(initial)
    assert {edge: regions.owner(edge) for edge in initial} == initial
    assert 8 <= len(regions.groups) <= 100
    assert any(len(edges) > 1 for edges in regions.groups.values())
    assert all(len({initial[edge] for edge in edges}) == 1
               for edges in regions.groups.values())


def test_builder_preserves_busy_corridor_and_splits_disconnected_owner_pieces(tmp_path):
    import networkx as nx
    from parallel_sumo_open.ownership import build_region_directory

    roads = [(f"road{i}" if i not in (6, 7) else f"arterial#{i}", f"n{i:02d}", f"n{i+1:02d}")
             for i in range(40)]
    path = write_network(tmp_path, roads)
    all_edges = [edge for edge, _, _ in roads]
    routes = {str(i): all_edges for i in range(10)}
    routes.update({f"busy{i}": ["arterial#6", "arterial#7"] for i in range(10)})
    initial = {edge: (0 if i < 20 else 1) for i, (edge, _, _) in enumerate(roads)}
    regions = build_region_directory(path, routes, initial, 2, regions_per_rank=1)
    assert regions.group_for_edge("arterial#6") == regions.group_for_edge("arterial#7")
    assert len(regions.groups) < len(roads) // 2
    endpoints = {edge: (source, target) for edge, source, target in roads}
    for members in regions.groups.values():
        graph = nx.Graph()
        graph.add_edges_from(endpoints[edge] for edge in members)
        assert nx.is_connected(graph)


def test_builder_splits_a_coarse_group_by_host_and_connected_component(tmp_path):
    import networkx as nx
    from parallel_sumo_open.ownership import build_region_directory

    roads = [(f"road{i}", f"n{i}", f"n{i+1}") for i in range(5)]
    initial = {edge: (1 if edge == "road2" else 0) for edge, _, _ in roads}
    regions = build_region_directory(write_network(tmp_path, roads), {}, initial, 2,
                                     regions_per_rank=1)
    assert {edge: regions.owner(edge) for edge in initial} == initial
    endpoints = {edge: (source, target) for edge, source, target in roads}
    for members in regions.groups.values():
        graph = nx.Graph()
        graph.add_edges_from(endpoints[edge] for edge in members)
        assert nx.is_connected(graph)
    assert regions.group_for_edge("road0") != regions.group_for_edge("road4")


def test_builder_rejects_missing_initial_owner_and_invalid_budget(tmp_path):
    from parallel_sumo_open.ownership import build_region_directory

    path = write_network(tmp_path, [("road", "a", "b")])
    with pytest.raises(ValueError, match="owner"):
        build_region_directory(path, {}, {}, 2)
    with pytest.raises(ValueError):
        build_region_directory(path, {}, {"road": 0}, 2, regions_per_rank=0)


def connector_network(monkeypatch, specifications, outgoing):
    from types import SimpleNamespace
    import sumolib

    class Edge:
        def __init__(self, edge_id, source, target, lengths, speed):
            self.edge_id, self.source, self.target = edge_id, source, target
            self.lengths, self.speed = lengths, speed

        def getID(self):
            return self.edge_id

        def getFromNode(self):
            return SimpleNamespace(getID=lambda: self.source)

        def getToNode(self):
            return SimpleNamespace(getID=lambda: self.target)

        def getLength(self):
            return self.lengths[0]

        def getSpeed(self):
            return self.speed

        def getLanes(self):
            return [SimpleNamespace(getLength=lambda length=length: length,
                                    getSpeed=lambda: self.speed) for length in self.lengths]

        def getOutgoing(self):
            return {edges[edge]: [] for edge in outgoing.get(self.edge_id, [])}

    edges = {spec[0]: Edge(*spec) for spec in specifications}
    network = SimpleNamespace(getEdges=lambda: list(edges.values()))
    monkeypatch.setattr(sumolib.net, "readNet", lambda path: network)
    return edges


def test_coalesce_short_connector_chain_includes_the_whole_long_successor(monkeypatch):
    from parallel_sumo_open.ownership import coalesce_short_connectors

    connector_network(monkeypatch, [
        ("s1", "a", "b", [0.27], 10), ("s2", "b", "c", [2], 10),
        ("long", "c", "d", [200], 10), ("after", "d", "e", [100], 10),
    ], {"s1": ["s2"], "s2": ["long"], "long": ["after"]})
    original = RegionDirectory({edge: [edge] for edge in ("s1", "s2", "long", "after")},
                               {"s1": 0, "s2": 1, "long": 2, "after": 3}, 8)
    routes = {"vehicle": ["s1", "s2", "long", "after"]}
    result = coalesce_short_connectors("unused", original, routes)
    assert result.groups[result.group_for_edge("s1")] == frozenset({"s1", "s2", "long"})
    assert result.owner("s1") == result.owner("s2") == result.owner("long") == 2
    assert result.owner("after") == 3
    assert result.run_end(routes["vehicle"], 0) == 3
    assert result.rank_count == 8 and result.epoch == 0
    assert set(result.edge_to_group) == set(original.edge_to_group)
    assert sum(map(len, result.groups.values())) == len(original.edge_to_group)
    assert original.hosts == {"s1": 0, "s2": 1, "long": 2, "after": 3}


def test_coalesce_branching_short_edge_unifies_every_normal_successor(monkeypatch):
    from parallel_sumo_open.ownership import coalesce_short_connectors

    connector_network(monkeypatch, [
        ("short", "a", "b", [1], 10), ("left", "b", "c", [400], 10),
        ("right", "b", "d", [100], 10), (":internal", "b", "x", [1], 10),
    ], {"short": ["left", "right", ":internal"]})
    original = RegionDirectory({edge: [edge] for edge in ("short", "left", "right")},
                               {"short": 0, "left": 1, "right": 2}, 8)
    result = coalesce_short_connectors("unused", original,
                                       {"a": ["short", "left"], "b": ["short", "right"]})
    assert len(result.groups) == 1
    assert result.owner("short") == result.owner("left") == result.owner("right") == 1
    assert result.groups[result.group_for_edge("short")] == frozenset({"short", "left", "right"})
    assert result.rank_count == 8


def test_coalesce_removes_only_component_edges_and_splits_remaining_old_group(monkeypatch):
    from parallel_sumo_open.ownership import coalesce_short_connectors

    connector_network(monkeypatch, [
        ("before", "a", "b", [100], 10), ("short", "b", "c", [1], 10),
        ("long", "c", "d", [100], 10), ("after", "d", "e", [100], 10),
        ("untouched", "x", "y", [100], 10),
    ], {"before": ["short"], "short": ["long"], "long": ["after"]})
    original = RegionDirectory({"large": ["before", "short", "long", "after"],
                                "untouched_group": ["untouched"]},
                               {"large": 0, "untouched_group": 4}, 8)
    result = coalesce_short_connectors("unused", original, {})
    assert result.groups[result.group_for_edge("short")] == frozenset({"short", "long"})
    assert result.group_for_edge("before") != result.group_for_edge("after")
    assert result.owner("before") == result.owner("after") == 0
    assert result.group_for_edge("untouched") == "untouched_group"
    assert result.owner("untouched") == 4
    assert set(result.edge_to_group) == set(original.edge_to_group)
    assert sum(map(len, result.groups.values())) == 5


def test_coalesce_closed_short_cycle_has_stable_ids_and_owner_ties(monkeypatch):
    from parallel_sumo_open.ownership import coalesce_short_connectors

    connector_network(monkeypatch, [
        ("a", "n1", "n2", [1], 10), ("b", "n2", "n3", [1], 10),
        ("c", "n3", "n1", [1], 10),
    ], {"a": ["b"], "b": ["c"], "c": ["a"]})
    first = RegionDirectory({"gc": ["c"], "ga": ["a"], "gb": ["b"]},
                            {"gc": 2, "ga": 1, "gb": 0}, 8)
    second = RegionDirectory({"gb": ["b"], "ga": ["a"], "gc": ["c"]},
                             {"gb": 0, "ga": 1, "gc": 2}, 8)
    result = coalesce_short_connectors("unused", first, {})
    again = coalesce_short_connectors("unused", second, {})
    assert result.groups == again.groups
    assert result.hosts == again.hosts
    assert len(result.groups) == 1
    assert {result.owner(edge) for edge in "abc"} == {0}
    assert result.run_end(["a", "b", "c", "a", "b"], 0) == 5
    repeated = coalesce_short_connectors("unused", result, {})
    assert repeated.groups == result.groups
    assert repeated.hosts == result.hosts


def test_coalesce_uses_the_shortest_lane_and_allows_terminal_short_edges(monkeypatch):
    from parallel_sumo_open.ownership import coalesce_short_connectors

    connector_network(monkeypatch, [
        ("mixed_lanes", "a", "b", [100, 0.27], 10),
        ("long", "b", "c", [100], 10), ("terminal", "x", "y", [0.27], 10),
    ], {"mixed_lanes": ["long"]})
    original = RegionDirectory({edge: [edge] for edge in ("mixed_lanes", "long", "terminal")},
                               {"mixed_lanes": 0, "long": 1, "terminal": 2}, 8)
    result = coalesce_short_connectors("unused", original, {})
    assert result.group_for_edge("mixed_lanes") == result.group_for_edge("long")
    assert result.owner("terminal") == 2
    assert result.run_end(["terminal"], 0) == 1


def test_coalesce_noop_and_disabled_threshold_preserve_directory(monkeypatch):
    from parallel_sumo_open.ownership import coalesce_short_connectors

    connector_network(monkeypatch, [("long", "a", "b", [15], 10)], {})
    original = RegionDirectory({"original": ["long"]}, {"original": 1}, 8)
    assert coalesce_short_connectors("unused", original, {}) is original
    assert coalesce_short_connectors("unused", original, {}, min_length=0) is original


@pytest.mark.parametrize("threshold", [-1, float("nan"), float("inf")])
def test_coalesce_rejects_invalid_threshold(threshold):
    from parallel_sumo_open.ownership import coalesce_short_connectors

    with pytest.raises(ValueError):
        coalesce_short_connectors("unused", RegionDirectory({}, {}, 8), {}, min_length=threshold)


def test_coalesce_rejects_noninitial_epoch():
    from parallel_sumo_open.ownership import coalesce_short_connectors

    regions = RegionDirectory({}, {}, 8, epoch=1)
    with pytest.raises(ValueError, match="epoch"):
        coalesce_short_connectors("unused", regions, {})


@pytest.mark.parametrize("members", [["long", "missing"], []])
def test_coalesce_rejects_network_directory_edge_coverage_mismatch(monkeypatch, members):
    from parallel_sumo_open.ownership import coalesce_short_connectors

    connector_network(monkeypatch, [("long", "a", "b", [100], 10)], {})
    original = RegionDirectory({"g": members} if members else {}, {"g": 0} if members else {}, 8)
    with pytest.raises(ValueError, match="coverage"):
        coalesce_short_connectors("unused", original, {})
