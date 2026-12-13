from collections import Counter
from types import SimpleNamespace

import pytest

from parallel_sumo_open.partitioning import _build_node_usage, _parse_route_statistics
from parallel_sumo_open.routing import decompose_routes
import networkx as nx


def test_refinement_balances_a_partition_with_multiple_existing_components():
    from parallel_sumo_open.algorithm import rebalance_partitions

    graph = nx.Graph()
    for node, weight in (("a", 4), ("b", 4), ("c", 4), ("target", 1)):
        graph.add_node(node, weight=weight)
    graph.add_edges_from((node, "target", {"weight": 1}) for node in ("a", "b", "c"))
    result = rebalance_partitions(graph, {0: ["a", "b", "c"], 1: ["target"]})
    loads = [sum(graph.nodes[node]["weight"] for node in nodes) for nodes in result.values()]
    assert max(loads) <= 8
    assert set(node for nodes in result.values() for node in nodes) == set(graph)


def test_refinement_continues_when_the_heaviest_group_cannot_move():
    from parallel_sumo_open.algorithm import rebalance_partitions

    graph = nx.Graph()
    for node, weight in (("fixed", 10), ("large", 6), ("small", 3), ("target", 1)):
        graph.add_node(node, weight=weight)
    graph.add_edges_from((a, b, {"weight": 1}) for a,b in (
        ("fixed", "small"), ("small", "large"), ("large", "target")))
    result = rebalance_partitions(graph, {0: ["fixed"], 1: ["large", "small"], 2: ["target"]})
    loads = [sum(graph.nodes[node]["weight"] for node in nodes) for nodes in result.values()]
    assert sum(load**2 for load in loads) < 10**2 + 9**2 + 1**2
    assert all(nodes for nodes in result.values())


def test_refinement_does_not_trade_a_small_load_gain_for_a_busy_cut():
    from parallel_sumo_open.algorithm import rebalance_partitions

    graph = nx.Graph()
    for node, weight in (("arterial", 6), ("junction", 4), ("target", 1)):
        graph.add_node(node, weight=weight)
    graph.add_edge("arterial", "junction", weight=1000)
    graph.add_edge("arterial", "target", weight=1)
    result = rebalance_partitions(graph, {0: ["arterial", "junction"], 1: ["target"]})
    owners = {node: rank for rank,nodes in result.items() for node in nodes}
    assert owners["arterial"] == owners["junction"]


def test_busy_junction_stays_grouped_during_load_balancing():
    from parallel_sumo_open.partitioning import _group_busy_roads

    graph = nx.Graph()
    for node in range(20):
        graph.add_node(str(node), weight=1.0, traffic=0.0)
    graph.add_edges_from((str(i), str(i + 1), {"weight": 1, "traffic": 1, "road_ids": set()})
                         for i in range(19))
    for node in ("4", "5", "6"):
        graph.nodes[node]["traffic"] = 1000
    graph["4"]["5"].update(traffic=500, road_ids={"arterial"})
    graph["5"]["6"].update(traffic=500, road_ids={"arterial"})

    coarse = _group_busy_roads(graph, 4)
    groups = [set(data["members"]) for _, data in coarse.nodes(data=True)]
    assert any({"4", "5", "6"} <= group for group in groups)
    assert set().union(*groups) == set(graph)
    assert sum(map(len, groups)) == len(graph)
    assert len(groups) >= 4
    assert max(data["weight"] for _, data in coarse.nodes(data=True)) <= 5.25


def test_protected_groups_can_be_split_at_the_load_limit():
    from parallel_sumo_open.partitioning import _group_busy_roads

    graph = nx.path_graph([str(i) for i in range(24)])
    nx.set_node_attributes(graph, 1.0, "weight")
    nx.set_node_attributes(graph, 1000, "traffic")
    for _, _, data in graph.edges(data=True):
        data.update(weight=100, traffic=100, road_ids={"long_arterial"})
    coarse = _group_busy_roads(graph, 4)
    assert len(coarse) >= 4
    assert max(data["weight"] for _, data in coarse.nodes(data=True)) <= 6.3
    assert sum(data["weight"] for _, data in coarse.nodes(data=True)) == 24


def test_partition_keeps_protected_junction_through_refinement(tmp_path, monkeypatch):
    from parallel_sumo_open import partitioning

    graph = nx.path_graph([str(i) for i in range(24)])
    nx.set_node_attributes(graph, 1.0, "weight")
    nx.set_node_attributes(graph, 0.0, "traffic")
    for _, _, data in graph.edges(data=True):
        data.update(weight=1, traffic=1)
    for a, b in (("7", "8"), ("8", "9")):
        graph[a][b].update(weight=1000, traffic=1000)
    graph.nodes["8"]["traffic"] = 2000
    monkeypatch.setattr(partitioning, "_build_partition_graph", lambda *args, **kwargs: (graph, {}))

    result = partitioning.partition(tmp_path / "net", tmp_path / "demand.xml", 4)
    owners = {node: rank for rank, nodes in result.items() for node in nodes}
    assert set(result) == set(range(4))
    assert set(owners) == set(graph)
    assert sum(map(len, result.values())) == len(graph)
    assert owners["7"] == owners["8"] == owners["9"]


def test_partition_graph_accumulates_reverse_edges_and_measured_load(tmp_path, monkeypatch):
    from parallel_sumo_open import partitioning

    nodes = {
        name: SimpleNamespace(getID=lambda name=name: name, getCoord=lambda: (0, 0))
        for name in ("a", "b")
    }
    roads = [
        SimpleNamespace(
            getID=lambda eid=eid: eid,
            getFromNode=lambda a=a: nodes[a],
            getToNode=lambda b=b: nodes[b],
            getLength=lambda: 100.0, getSpeed=lambda: 10.0, getLaneNumber=lambda: 1,
        )
        for eid, a, b in (("ab", "a", "b"), ("ba", "b", "a"))
    ]
    monkeypatch.setattr(partitioning.sumolib.net, "readNet",
                        lambda path: SimpleNamespace(getNodes=lambda: list(nodes.values()),
                                                     getEdges=lambda: roads))
    routes = tmp_path / "demand.xml"
    routes.write_text(
        '<routes><vehicle id="v" depart="0"><route edges="ab ba ab"/></vehicle></routes>'
    )

    graph, _ = partitioning._build_partition_graph("unused", routes,
                                                  edge_workloads={"ab": 50, "ba": 80})
    assert graph["a"]["b"]["traffic"] == 3
    assert graph["a"]["b"]["weight"] > 3
    assert graph.nodes["a"]["weight"] == 52
    assert graph.nodes["b"]["weight"] == 81
    with pytest.raises(ValueError, match="workload"):
        partitioning._build_partition_graph("unused", routes, edge_workloads={"ab": float("nan")})


def test_build_node_usage_accumulates_edge_and_start_flow() -> None:
    network_edges = {
        "edge_a": ("n1", "n2", 100.0),
        "edge_b": ("n2", "n3", 120.0),
    }

    node_usage = _build_node_usage(
        edge_usage=Counter({"edge_a": 4, "edge_b": 2}),
        start_edges=Counter({"edge_a": 3}),
        network_edges=network_edges,
    )

    assert node_usage["n1"] == 5.0
    assert node_usage["n2"] == 3.0
    assert node_usage["n3"] == 1.0


def test_route_statistics_count_named_routes(tmp_path):
    routes = tmp_path / "test.rou.xml"
    routes.write_text(
        '<routes><route id="shared" edges="a b"/>'
        '<vehicle id="v1" route="shared" depart="0"/>'
        '<vehicle id="v2" depart="1"><route edges="a c"/></vehicle></routes>'
    )
    assert _parse_route_statistics(routes) == (Counter(a=2, b=1, c=1), Counter(a=2))


@pytest.mark.parametrize(
    "demand, message",
    [
        ('<vehicle id="v" depart="0" route="missing"/>', "missing"),
        ('<flow id="f" route="r" begin="0" end="100" number="3"/>', "flow"),
    ],
)
def test_route_statistics_rejects_unsupported_demand(tmp_path, demand, message):
    routes = tmp_path / "test.rou.xml"
    routes.write_text(f"<routes>{demand}</routes>")
    with pytest.raises(ValueError, match=message):
        _parse_route_statistics(routes)


def test_route_decomposition_indexes_partition_edges_once():
    class EdgeList(list):
        def __contains__(self, edge):
            raise AssertionError("repeated linear search of partition edge lists")

    partitions = {0: EdgeList(["a", "b"]), 1: EdgeList(["c", "b"])}
    _, routes = decompose_routes({"v": ["a", "b", "c", "a"]}, partitions)
    assert routes == {"v": [["a", "b"], ["c"], ["a"]]}
