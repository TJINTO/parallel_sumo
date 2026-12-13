"""Two in-memory ranks exercise collective ordering without starting MPI or SUMO."""

from copy import deepcopy
from threading import Barrier, Thread, local
from types import SimpleNamespace

import pytest

from parallel_sumo_open import dynamic
from parallel_sumo_open.transfer import TransferLedger


class World:
    def __init__(self, size=2):
        self.size = size
        self.barrier = Barrier(size, timeout=3)
        self.payloads = {}
        self.results = {}

    def comm(self, rank):
        world = self

        class Comm:
            size = world.size
            call = 0

            def exchange(self, value, kind, root=0):
                index = self.call
                self.call += 1
                world.payloads[index, rank] = deepcopy(value)
                world.barrier.wait()
                values = [world.payloads[index, r] for r in range(world.size)]
                if kind == "bcast":
                    result = values[root]
                elif kind == "gather":
                    result = values if rank == root else None
                else:
                    result = values
                world.barrier.wait()
                return deepcopy(result)

            def gather(self, value, root=0):
                return self.exchange(value, "gather", root)

            def bcast(self, value, root=0):
                return self.exchange(value, "bcast", root)

            def allgather(self, value):
                return self.exchange(value, "allgather")

        return Comm()


class VehicleAPI:
    def __init__(self, sim, states):
        self.sim = sim
        self.states = deepcopy(states)
        self.fail_move = None
        self.fail_remove = None
        self.removed = []

    def getIDList(self):
        return tuple(vid for vid, state in self.states.items() if state["active"])

    def getLoadedIDList(self):
        return tuple(self.states)

    def getRoadID(self, vid):
        return self.states[vid]["lane"].rsplit("_", 1)[0]

    def getLaneID(self, vid):
        return self.states[vid]["lane"]

    def getLanePosition(self, vid):
        return self.states[vid]["pos"]

    def getRouteIndex(self, vid):
        return self.states[vid]["index"]

    def getRoute(self, vid):
        return self.states[vid]["route"]

    def getSpeed(self, vid):
        return self.states[vid]["speed"]

    def getAcceleration(self, vid):
        return self.states[vid]["accel"]

    def getTypeID(self, vid):
        return self.states[vid]["type"]

    def getVehicleClass(self, vid):
        return "passenger"

    def getSpeedFactor(self, vid):
        return self.states[vid]["factor"]

    def getLength(self, vid):
        return 5.0

    def getMinGap(self, vid):
        return 2.5

    def getDecel(self, vid):
        return 4.5

    def getDrivingDistance(self, vid, edge, pos):
        return 1000.0

    def getStops(self, vid, limit=0):
        return self.states[vid].get("stops", ())

    def add(self, vehID, routeID, **kwargs):
        if vehID in self.states:
            raise ValueError("duplicate vehicle")
        route = self.sim.routes[routeID]
        self.states[vehID] = dict(active=False, lane=route[0] + "_0", pos=0.0, index=0,
                                  route=route, speed=0.0, accel=0.0, type=kwargs.get("typeID"), factor=1.0)

    def moveTo(self, vid, lane, pos):
        if self.fail_move == vid:
            raise RuntimeError("injected move failure")
        self.states[vid].update(active=True, lane=lane, pos=pos)
        self.sim.departed.append(vid)

    def setPreviousSpeed(self, vid, speed, acceleration):
        self.states[vid].update(speed=speed, accel=acceleration)

    def setSpeedFactor(self, vid, factor):
        self.states[vid]["factor"] = factor

    def remove(self, vid):
        if self.fail_remove == vid:
            raise RuntimeError("injected remove failure")
        state = self.states.pop(vid)
        self.removed.append(vid)
        if state["active"]:
            self.sim.arrived.append(vid)
        if self.sim.late_on_remove:
            self.sim.arrived.append(self.sim.late_on_remove)
            self.states.pop(self.sim.late_on_remove, None)
            self.sim.late_on_remove = None


class Sim:
    def __init__(self, states):
        self.time = 321.0
        self.routes = {}
        self.arrived = []
        self.departed = []
        self.late_on_remove = None
        self.vehicle = VehicleAPI(self, states)
        self.route = SimpleNamespace(getIDList=lambda: tuple(self.routes),
                                     add=lambda rid, edges: self.routes.__setitem__(rid, list(edges)),
                                     getEdges=lambda rid: self.routes[rid])
        self.lane = SimpleNamespace(getLength=lambda lane: 1000.0, getAllowed=lambda lane: (),
                                    getDisallowed=lambda lane: ())
        self.simulation = SimpleNamespace(getTime=lambda: self.time, getDeltaT=lambda: 1.0,
                                          getArrivedIDList=lambda: tuple(self.arrived),
                                          getDepartedIDList=lambda: tuple(self.departed),
                                          getPendingVehicles=lambda: (),
                                          getStartingTeleportIDList=lambda: (),
                                          getEndingTeleportIDList=lambda: ())


def make_state(edge, pos=50.0, *, active=True):
    return dict(active=active, lane=edge + "_0", pos=pos, index=1,
                route=["before", edge, "tail"], speed=10.0, accel=-0.5, type="car", factor=1.12)


def scenario():
    states = {f"v{i}": make_state(f"e{i // 2}", 50.0 + 20.0 * (i % 2)) for i in range(8)}
    segments = {vid: [["prior"], state["route"], ["after"]] for vid, state in states.items()}
    owners = {"prior": 0, "before": 0, "tail": 0, "after": 0, **{f"e{i}": 0 for i in range(4)}}
    return [Sim(states), Sim({})], segments, owners


def run_world(monkeypatch, sims, segments, owners, *, ledgers=None, cpu=None, guard_failure=False, guard_advance=False):
    world = World()
    context = local()
    monkeypatch.setattr(dynamic, "traci", SimpleNamespace())

    class Proxy:
        def __getattr__(self, name):
            return getattr(sims[context.rank], name)

    monkeypatch.setattr(dynamic, "traci", Proxy())
    ledgers = ledgers or [TransferLedger(), TransferLedger()]
    active = [set(sim.vehicle.getIDList()) for sim in sims]
    snapshots = [{vid: object() for vid in ids} for ids in active]
    counts = [{vid: 1 for vid in segments}, {**{vid: 0 for vid in segments}, "unrelated": 7}]
    results = [None, None]
    errors = [None, None]
    guards = [[], []]

    def worker(rank):
        context.rank = rank

        def boundary_stop(vid, count, **kwargs):
            guards[rank].append((vid, count))
            if guard_failure and rank == 1:
                raise RuntimeError("injected guard failure")
            if guard_advance and rank == 1:
                sims[rank].time += 1.0
            ledgers[rank].boundary_lanes[vid] = "tail_0"
            sims[rank].vehicle.states[vid]["stops"] = ("guard",)

        try:
            results[rank] = dynamic.sumo_snapshot_v3(
                320.5, rank, world.comm(rank), segments, {}, counts[rank], ledgers[rank], None,
                edges_of_partitions=owners, boundary_stop=boundary_stop,
                staged_inbound_transfers={}, active_vehicle_ids=active[rank],
                last_snapshots=snapshots[rank], compute_seconds=None if cpu is None else cpu[rank],
            )
        except BaseException as exc:
            errors[rank] = exc

    threads = [Thread(target=worker, args=(rank,), daemon=True) for rank in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert not any(thread.is_alive() for thread in threads), "collective ordering deadlocked"
    return SimpleNamespace(results=results, errors=errors, active=active, snapshots=snapshots,
                           counts=counts, ledgers=ledgers, guards=guards)


def test_transaction_preserves_unique_cars_pose_count_and_segment_offset(monkeypatch):
    sims, segments, owners = scenario()
    result = run_world(monkeypatch, sims, segments, owners)
    assert result.errors == [None, None]
    assert len(result.active[0]) == 6
    assert len(result.active[1]) == 2
    assert not result.active[0] & result.active[1]
    assert len(result.active[0] | result.active[1]) == 8
    for vid in result.active[1]:
        state = sims[1].vehicle.states[vid]
        assert state["route"] == segments[vid][1][1:]
        assert state["speed"] == 10.0 and state["accel"] == -0.5 and state["factor"] == 1.12
        assert state["type"] == "car"
        assert result.ledgers[1].segment_route_offsets[vid] == 1
        assert result.counts[1][vid] == 1
        assert vid not in result.snapshots[0]
    assert result.counts[1]["unrelated"] == 7


def test_failed_prepare_rolls_back_active_and_pending_targets_keeps_sources(monkeypatch):
    sims, segments, owners = scenario()
    sims[1].vehicle.fail_move = "v1"
    result = run_world(monkeypatch, sims, segments, owners)
    assert result.errors == [None, None]
    assert len(result.active[0]) == 8 and not result.active[1]
    assert not sims[1].vehicle.getLoadedIDList()
    assert not result.ledgers[1].segment_route_offsets
    assert not result.ledgers[1].boundary_lanes
    assert not sims[0].vehicle.removed
    assert result.ledgers[0].rebalance_stats["last_attempt"] == 320.5
    assert result.ledgers[0].rebalance_stats["epoch"] == 10


@pytest.mark.parametrize("conflict", ["loaded", "pending", "occupied"])
def test_target_conflict_keeps_existing_vehicle_and_rejects_whole_batch(monkeypatch, conflict):
    sims, segments, owners = scenario()
    ledgers = [TransferLedger(), TransferLedger()]
    # Leave exactly one eligible road so rejecting it cannot be hidden by a
    # successful migration of an unrelated safe road.
    for vid in ("v2", "v4", "v6"):
        ledgers[0].deferred_stops[vid] = (0, "tail", 0, 999.9)
    if conflict == "loaded":
        sims[1].vehicle.states["v0"] = make_state("other", active=False)
    elif conflict == "pending":
        ledgers[1].awaiting_insertion["v0"] = SimpleNamespace(vehicle_id="v0", lane_id="e0_0", route_segment=["e0"])
    else:
        sims[1].vehicle.states["other"] = make_state("e0")
    result = run_world(monkeypatch, sims, segments, owners, ledgers=ledgers)
    assert result.errors == [None, None]
    assert not sims[0].vehicle.removed
    assert not sims[1].vehicle.removed
    assert len(result.active[0]) == 8


def test_source_road_with_one_pending_member_is_not_partially_moved(monkeypatch):
    sims, segments, owners = scenario()
    ledgers = [TransferLedger(), TransferLedger()]
    ledgers[0].deferred_stops["v0"] = (0, "tail", 0, 999.9)
    result = run_world(monkeypatch, sims, segments, owners, ledgers=ledgers)
    assert result.errors == [None, None]
    assert {"v0", "v1"} <= result.active[0]
    assert len(result.active[1]) == 2


def test_commit_filters_synthetic_arrivals_but_keeps_unrelated_flushed_arrival(monkeypatch):
    sims, segments, owners = scenario()
    sims[0].vehicle.states["late"] = make_state("outside")
    sims[0].late_on_remove = "late"
    result = run_world(monkeypatch, sims, segments, owners)
    assert result.errors == [None, None]
    assert result.ledgers[0].rebalance_arrivals == ["late"]
    assert not result.ledgers[1].rebalance_arrivals
    assert "late" not in result.active[0]
    assert not set(result.ledgers[0].rebalance_arrivals) & result.active[1]


def test_guard_failure_rolls_back_before_source_removal(monkeypatch):
    sims, segments, owners = scenario()
    result = run_world(monkeypatch, sims, segments, owners, guard_failure=True)
    assert result.errors == [None, None]
    assert len(result.active[0]) == 8 and not result.active[1]
    assert not sims[1].vehicle.getLoadedIDList()


def test_source_removal_failure_is_reported_on_every_rank(monkeypatch):
    sims, segments, owners = scenario()
    sims[0].vehicle.fail_remove = "v0"
    result = run_world(monkeypatch, sims, segments, owners)
    assert all(isinstance(exc, RuntimeError) for exc in result.errors)
    assert all("commit" in str(exc).lower() for exc in result.errors)


def test_boundary_distance_does_not_assume_current_lane_exists_on_last_edge(monkeypatch):
    sims, segments, owners = scenario()
    for state in sims[0].vehicle.states.values():
        state["lane"] = state["lane"].rsplit("_", 1)[0] + "_2"

    def length(lane):
        if lane == "tail_2":
            raise ValueError("last edge has only one lane")
        return 1000.0

    sims[0].lane.getLength = length
    result = run_world(monkeypatch, sims, segments, owners)
    assert result.errors == [None, None]
    assert len(result.active[1]) == 2


def test_recent_arrival_id_is_not_reused_as_a_migration_destination(monkeypatch):
    sims, segments, owners = scenario()
    sims[1].arrived = ["v0"]
    ledgers = [TransferLedger(), TransferLedger()]
    for vid in ("v2", "v4", "v6"):
        ledgers[0].deferred_stops[vid] = (0, "tail", 0, 999.9)
    result = run_world(monkeypatch, sims, segments, owners, ledgers=ledgers)
    assert result.errors == [None, None]
    assert not sims[0].vehicle.removed
    assert not sims[1].vehicle.getLoadedIDList()


def test_compute_seconds_drives_load_gate_even_when_vehicle_counts_match(monkeypatch):
    sims, segments, owners = scenario()
    for i in range(8, 16):
        vid = f"v{i}"
        sims[1].vehicle.states[vid] = make_state(f"e{i // 2}", 50.0 + 20.0 * (i % 2))
        segments[vid] = [["prior"], sims[1].vehicle.states[vid]["route"], ["after"]]
    result = run_world(monkeypatch, sims, segments, owners, cpu=[12.0, 4.0])
    assert result.errors == [None, None]
    assert len(result.active[0]) == 6 and len(result.active[1]) == 10
    assert result.ledgers[0].rebalance_stats["load_metric"] == "compute_seconds"


def test_rebalance_missing_context_fails_collectively_at_checkpoint(monkeypatch):
    class Comm:
        def gather(self, value, root=0):
            if "active_count" in value:
                return [dict(value, active_count=8), dict(value, active_count=0)]
            return [value]

        def bcast(self, value, root=0):
            return value

    with pytest.raises(RuntimeError, match="requires context.*edges_of_partitions"):
        dynamic.sumo_snapshot_v3(320.5, 0, Comm(), {}, {}, {}, TransferLedger(), None)


def test_previous_migration_offset_accumulates_and_source_metadata_is_cleared(monkeypatch):
    sims, segments, owners = scenario()
    ledgers = [TransferLedger(), TransferLedger()]
    for vid, state in sims[0].vehicle.states.items():
        edge = state["lane"].rsplit("_", 1)[0]
        state["route"] = ["repeat", edge, "tail"]
        segments[vid][1] = ["before", "repeat", edge, "tail"]
        ledgers[0].segment_route_offsets[vid] = 1
        ledgers[0].boundary_lanes[vid] = "tail_0"
    result = run_world(monkeypatch, sims, segments, owners, ledgers=ledgers)
    assert result.errors == [None, None]
    for vid in result.active[1]:
        assert ledgers[1].segment_route_offsets[vid] == 2
        assert vid not in ledgers[0].segment_route_offsets
        assert vid not in ledgers[0].boundary_lanes
        assert sims[1].vehicle.getRoute(vid) == segments[vid][1][2:]


def test_unsafe_boundary_position_is_refused_without_modifying_sumo(monkeypatch):
    sims, segments, owners = scenario()
    sims[0].vehicle.getDrivingDistance = lambda *args: 5.0
    result = run_world(monkeypatch, sims, segments, owners)
    assert result.errors == [None, None]
    assert len(result.active[0]) == 8 and not result.active[1]
    assert not sims[0].vehicle.removed


def test_safe_add_never_removes_an_existing_pending_id(monkeypatch):
    sim = Sim({"v": make_state("e", active=False)})
    monkeypatch.setattr(dynamic, "traci", sim)
    with pytest.raises(ValueError, match="already has loaded vehicle"):
        dynamic._safe_add_rebalanced_vehicle("v", ["e"], "route", 50.0, 10.0, "0")
    assert "v" in sim.vehicle.getLoadedIDList()
    assert not sim.vehicle.removed


def test_planner_exception_is_broadcast_instead_of_stranding_other_ranks(monkeypatch):
    sims, segments, owners = scenario()

    def fail(states):
        raise RuntimeError("injected planner failure")

    monkeypatch.setattr(dynamic, "_plan_rebalance_groups", fail)
    result = run_world(monkeypatch, sims, segments, owners)
    assert all(isinstance(exc, RuntimeError) for exc in result.errors)
    assert all("injected planner failure" in str(exc) for exc in result.errors)


def test_nonfinite_target_pose_rolls_back_instead_of_passing_comparison(monkeypatch):
    sims, segments, owners = scenario()
    get_speed = sims[1].vehicle.getSpeed
    sims[1].vehicle.getSpeed = lambda vid: float("nan") if vid == "v0" else get_speed(vid)
    result = run_world(monkeypatch, sims, segments, owners)
    assert result.errors == [None, None]
    assert len(result.active[0]) == 8 and not result.active[1]
    assert not sims[1].vehicle.getLoadedIDList()


@pytest.mark.parametrize("method,value", [("getTypeID", "wrong"), ("getSpeedFactor", 0.8), ("getAcceleration", 3.0)])
def test_target_vehicle_properties_are_verified_before_source_commit(monkeypatch, method, value):
    sims, segments, owners = scenario()
    setattr(sims[1].vehicle, method, lambda vid: value)
    result = run_world(monkeypatch, sims, segments, owners)
    assert result.errors == [None, None]
    assert len(result.active[0]) == 8 and not result.active[1]
    assert not sims[1].vehicle.getLoadedIDList()


def test_prepare_time_drift_rolls_back_and_stops_all_ranks(monkeypatch):
    sims, segments, owners = scenario()
    result = run_world(monkeypatch, sims, segments, owners, guard_advance=True)
    assert all(isinstance(exc, RuntimeError) for exc in result.errors)
    assert all("time" in str(exc).lower() for exc in result.errors)
    assert not sims[0].vehicle.removed
    assert not sims[1].vehicle.getLoadedIDList()


def test_target_vehicle_body_spanning_preceding_road_reserves_that_road(monkeypatch):
    sims, segments, owners = scenario()
    sims[0].vehicle.states["v0"]["pos"] = 980.0
    sims[0].vehicle.states["v1"]["pos"] = 999.0
    sims[1].vehicle.states["straddles"] = make_state("next", 2.0)
    sims[1].vehicle.states["straddles"]["route"] = ["e0", "next", "tail"]
    ledgers = [TransferLedger(), TransferLedger()]
    for vid in ("v2", "v4", "v6"):
        ledgers[0].deferred_stops[vid] = (0, "tail", 0, 999.9)
    result = run_world(monkeypatch, sims, segments, owners, ledgers=ledgers)
    assert result.errors == [None, None]
    assert not sims[0].vehicle.removed
    assert "straddles" in sims[1].vehicle.getIDList()


def test_source_vehicle_body_spanning_road_prevents_partial_road_group(monkeypatch):
    sims, segments, owners = scenario()
    sims[0].vehicle.states["straddles"] = make_state("next", 2.0)
    sims[0].vehicle.states["straddles"]["route"] = ["e0", "next", "tail"]
    result = run_world(monkeypatch, sims, segments, owners)
    assert result.errors == [None, None]
    assert {"v0", "v1", "straddles"} <= result.active[0]
    assert len(result.active[1]) == 2


def test_balanced_compute_gate_does_not_capture_vehicle_states(monkeypatch):
    sims, segments, owners = scenario()

    def unexpected(*args):
        raise AssertionError("balanced cheap gate must not fetch full SUMO state")

    monkeypatch.setattr(dynamic, "_capture_rebalance_state", unexpected)
    result = run_world(monkeypatch, sims, segments, owners, cpu=[1.0, 1.0])
    assert result.errors == [None, None]
    assert not result.active[1]
    assert result.ledgers[0].rebalance_stats["checkpoints"] == 1
    assert "last_attempt" not in result.ledgers[0].rebalance_stats


def test_no_feasible_group_records_attempt_for_local_retry_cooldown(monkeypatch):
    sims, segments, owners = scenario()
    sims[0].vehicle.getDrivingDistance = lambda *args: 5.0
    result = run_world(monkeypatch, sims, segments, owners)
    assert result.errors == [None, None]
    assert result.ledgers[0].rebalance_stats["last_attempt"] == 320.5
    assert result.results[0][1] is None
