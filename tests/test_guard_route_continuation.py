"""Route-aware boundary guard contracts using the real runtime lane selector.

These tests start neither SUMO nor an MPI job. The graph exposes only the
native read APIs needed by ``RegionRuntime._lane``. It deliberately has no
vehicle.getBestLanes: SUMO 1.21's public getter returns no rows before departure.
This is a bounded geometric guard policy, not a clone of native best-lane or
lane-changing behavior.
"""
from types import SimpleNamespace
from zlib import crc32

import pytest

from parallel_sumo_open.regional_runtime import RegionRuntime


VID = "8780"  # The old three-candidate CRC choice is the dead-end lane a_2.


def _link(target, via=""):
    # SUMO 1.21 lane.getLinks returns eight fields. The approached normal lane
    # is field 0; the approached internal/via lane is field 4, not field 1.
    return target, True, True, False, via, "M", "s", 0.0


class _NativeGraph:
    def __init__(self, lengths, links=None, *, classes=None):
        self.lengths = dict(lengths)
        self.links = dict(links or {})
        self.allowed = {}
        self.disallowed = {}
        self.classes = dict(classes or {})
        self.calls = []

    def getVehicleClass(self, vehicle_id):
        self.calls.append(("getVehicleClass", vehicle_id))
        return self.classes.get(vehicle_id, "passenger")

    def getLaneNumber(self, edge):
        self.calls.append(("getLaneNumber", edge))
        lanes = [lane for lane in self.lengths if lane.rsplit("_", 1)[0] == edge]
        if not lanes:
            raise AssertionError(f"Unknown edge queried: {edge}")
        return len(lanes)

    def getAllowed(self, lane):
        self.calls.append(("getAllowed", lane))
        self.lengths[lane]
        return self.allowed.get(lane, ())

    def getDisallowed(self, lane):
        self.calls.append(("getDisallowed", lane))
        self.lengths[lane]
        return self.disallowed.get(lane, ())

    def getLinks(self, lane):
        self.calls.append(("getLinks", lane))
        self.lengths[lane]
        return self.links.get(lane, ())

    def getLength(self, lane):
        self.calls.append(("getLength", lane))
        return self.lengths[lane]


def _runtime(graph, routes):
    runtime = RegionRuntime.__new__(RegionRuntime)
    runtime.t = SimpleNamespace(vehicle=graph, edge=graph, lane=graph)
    runtime.routes = {vehicle_id: list(route) for vehicle_id, route in routes.items()}
    runtime.lane_cache = {}
    return runtime


def _junction_graph():
    # The original Nanjing case reduced to its normal-edge connections:
    # a_2 -> b_2 ends; a_1 -> b_1 -> tiny_1 turns left; a_0 continues straight.
    lengths = {
        **{f"a_{i}": 142.70 for i in range(3)},
        **{f"b_{i}": 86.06 for i in range(3)},
        "tiny_0": 0.20,
        "tiny_1": 0.20,
        "c_0": 12.55,
        "d_0": 12.55,
    }
    links = {
        **{f"a_{i}": (_link(f"b_{i}"),) for i in range(3)},
        "b_0": (_link("tiny_0"),),
        "b_1": (_link("tiny_1"),),
        "tiny_0": (_link("c_0"),),
        "tiny_1": (_link("d_0"),),
    }
    return _NativeGraph(lengths, links)


def _parallel_graph(count=2, edges=("a", "b", "c"), length=100.0):
    lengths = {f"{edge}_{i}": length for edge in edges for i in range(count)}
    links = {
        f"{edge}_{i}": (_link(f"{following}_{i}"),)
        for edge, following in zip(edges, edges[1:])
        for i in range(count)
    }
    return _NativeGraph(lengths, links)


def test_guard_selects_straight_route_continuation_before_crc():
    runtime = _runtime(_junction_graph(), {VID: ["a", "b", "tiny", "c"]})

    guard = runtime._lane(VID, 1)

    assert guard[:4] == (1, "a_0", "a", 0)
    assert guard[4] == pytest.approx(142.60)


def test_guard_cache_distinguishes_routes_with_the_same_first_two_edges():
    runtime = _runtime(_junction_graph(), {
        VID: ["a", "b", "tiny", "c"],
        "left": ["a", "b", "tiny", "d"],
    })

    straight = runtime._lane(VID, 1)
    left = runtime._lane("left", 1)
    straight_again = runtime._lane(VID, 1)

    assert straight[1] == "a_0"
    assert left[1] == "a_1"
    assert straight_again == straight


@pytest.mark.parametrize("vehicle_id", [VID, "0", "same-distance"])
def test_equal_route_continuations_retain_crc_distribution(vehicle_id):
    runtime = _runtime(_parallel_graph(count=3), {vehicle_id: ["a", "b", "c"]})

    guard = runtime._lane(vehicle_id, 1)

    expected = crc32(vehicle_id.encode("utf-8")) % 3
    assert guard[:4] == (1, f"a_{expected}", "a", expected)
    assert guard[4] == pytest.approx(99.9)


def test_terminal_next_edge_does_not_require_an_unrequested_continuation():
    graph = _parallel_graph(edges=("a", "b"))
    expected = crc32(VID.encode("utf-8")) % 2
    other = 1 - expected
    # Only the other lane has a long outgoing path, but b is the true route
    # destination. Both a lanes therefore have the same useful continuation.
    graph.lengths["outside_0"] = 10_000.0
    graph.links[f"b_{other}"] = (_link("outside_0"),)
    runtime = _runtime(graph, {VID: ["a", "b"]})

    guard = runtime._lane(VID, 1)

    assert guard[1] == f"a_{expected}"


@pytest.mark.parametrize("place", ["source", "target", "via"])
@pytest.mark.parametrize("permission", ["allowed", "disallowed"])
def test_guard_respects_class_permissions_on_source_target_and_via(place, permission):
    graph = _parallel_graph()
    restricted = crc32(VID.encode("utf-8")) % 2
    permitted = 1 - restricted
    lane = f"a_{restricted}" if place == "source" else f"b_{restricted}"
    if place == "via":
        lane = f":ab_{restricted}"
        graph.lengths[lane] = 5.0
        graph.links[f"a_{restricted}"] = (_link(f"b_{restricted}", lane),)
    getattr(graph, permission)[lane] = ("bus",) if permission == "allowed" else ("passenger",)
    runtime = _runtime(graph, {VID: ["a", "b", "c"]})

    guard = runtime._lane(VID, 1)

    assert guard[1] == f"a_{permitted}"


def test_guard_permission_cache_is_separate_for_each_vehicle_class():
    graph = _parallel_graph()
    graph.classes.update(car="passenger", bus="bus")
    graph.allowed.update(b_0=("passenger",), b_1=("bus",))
    runtime = _runtime(graph, {"car": ["a", "b", "c"], "bus": ["a", "b", "c"]})

    car = runtime._lane("car", 1)
    bus = runtime._lane("bus", 1)

    assert car[1] == "a_0"
    assert bus[1] == "a_1"


def test_later_lane_change_does_not_require_a_direct_lane_path_to_terminal():
    graph = _NativeGraph(
        {"a_0": 100.0, "a_1": 100.0,
         "b_0": 500.0, "b_1": 500.0, "b_2": 500.0, "c_0": 100.0},
        {"a_0": (_link("b_0"),), "a_1": (_link("b_1"),),
         "b_2": (_link("c_0"),)},
    )
    # Either source lane reaches b legally. Reaching c later requires a
    # lateral change on b; a static direct-link score must not reject both.
    runtime = _runtime(graph, {VID: ["a", "b", "c"]})

    guard = runtime._lane(VID, 1)

    assert guard[1] in {"a_0", "a_1"}
    assert guard[4] == pytest.approx(99.9)


def test_guard_route_lookup_is_bounded_to_nine_normal_edges():
    edges = tuple(f"e{i}" for i in range(64))
    graph = _parallel_graph(edges=edges, length=500.0)
    runtime = _runtime(graph, {VID: edges})

    guard = runtime._lane(VID, 1)

    expected = crc32(VID.encode("utf-8")) % 2
    assert guard[1] == f"e0_{expected}"
    queried_edges = {
        value if method == "getLaneNumber" else value.rsplit("_", 1)[0]
        for method, value in graph.calls
        if method != "getVehicleClass" and not value.startswith(":")
    }
    # This caps work for the proposed geometric guard rule. Native SUMO's
    # separate braking-distance extension can exceed nine edges; this test
    # does not claim to reproduce that complete vehicle-dependent algorithm.
    assert queried_edges <= set(edges[:9])
