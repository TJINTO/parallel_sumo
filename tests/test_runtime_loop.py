from parallel_sumo_open.simulation import (
    LegacyPendingSend,
    VehicleSnapshot,
    _drain_acknowledged_transfers,
    _drain_completed_legacy_send_requests,
    _partition_owned_vehicle_ids,
    _plan_outbound_transfers,
    _raise_if_legacy_send_requests_timed_out,
    _stage_sequence,
    _vehicles_ready_for_output,
)
from parallel_sumo_open.transfer import PendingTransfer, TransferLedger, build_transfer_id
from types import SimpleNamespace
import pytest


def test_neighbor_exchange_batches_messages_and_checks_simulation_tick(monkeypatch):
    from parallel_sumo_open import simulation

    calls = []

    class Comm:
        def isend(self, packet, dest, tag):
            calls.append(("send", dest, packet))
            return dest

        def recv(self, source, tag):
            return (12, [f"from-{source}"])

    monkeypatch.setattr(simulation, "MPI", SimpleNamespace(
        Request=SimpleNamespace(Waitall=lambda requests: calls.append(("wait", requests))),
    ))
    incoming = simulation._exchange_neighbor_batches(Comm(), [1, 2], {1: ["a", "b"]}, 12, 9)
    assert incoming == ["from-1", "from-2"]
    assert calls == [("send", 1, (12, ["a", "b"])), ("send", 2, (12, [])), ("wait", [1, 2])]


def test_neighbor_exchange_rejects_a_mismatched_simulation_tick(monkeypatch):
    from parallel_sumo_open import simulation

    comm = SimpleNamespace(isend=lambda *args, **kwargs: None,
                           recv=lambda **kwargs: (14, []))
    monkeypatch.setattr(simulation, "MPI", SimpleNamespace(
        Request=SimpleNamespace(Waitall=lambda requests: None),
    ))
    with pytest.raises(RuntimeError, match="tick"):
        simulation._exchange_neighbor_batches(comm, [1], {}, 12, 9)




def test_neighbor_graph_includes_reverse_ack_paths():
    from parallel_sumo_open import simulation

    routes = {"v": [["a"], ["b"], ["c"], ["a"]]}
    owners = {"a": 0, "b": 1, "c": 2}
    assert simulation._transfer_neighbors(routes, owners, 0) == [1, 2]
    assert simulation._transfer_neighbors(routes, owners, 3) == []



def test_dynamic_mode_keeps_the_batched_runtime(monkeypatch):
    from parallel_sumo_open import simulation

    monkeypatch.setattr(simulation, "ENABLE_REBALANCE", True)
    monkeypatch.setattr(simulation, "RUNTIME_MODE", "neighbor_sync")
    monkeypatch.setattr(simulation, "traci", SimpleNamespace(start=lambda *args: None, close=lambda: None))
    monkeypatch.setattr(simulation, "_run_neighbor_simulation", lambda *args: "batched")
    monkeypatch.setattr(simulation, "_run_reference_legacy_simulation", lambda *args: "legacy")
    assert simulation.run_simulation({}, {}, {}, "unused.cfg", {}, 0, None) == "batched"


def test_rebalance_late_arrivals_are_consumed_once():
    from parallel_sumo_open import simulation

    ledger = TransferLedger()
    ledger.rebalance_arrivals = ["already", "late", "late"]
    assert simulation._consume_rebalance_arrivals(ledger, ("already", "normal")) == ("already", "normal", "late")
    assert ledger.rebalance_arrivals == []
    assert simulation._consume_rebalance_arrivals(ledger, ()) == ()


def test_rebalance_checkpoint_precedes_new_boundary_requests(monkeypatch):
    from parallel_sumo_open import simulation

    events = []
    comm = SimpleNamespace(size=2, Dup=lambda: comm, Free=lambda: None,
                           allreduce=lambda value, op: 0)
    sim = SimpleNamespace(getDeltaT=lambda: 1, getMinExpectedNumber=lambda: 0,
                          getDepartedIDList=lambda: (), getArrivedIDList=lambda: (),
                          getStartingTeleportIDList=lambda: (), getEndingTeleportIDList=lambda: (),
                          getCollidingVehiclesIDList=lambda: ())
    monkeypatch.setattr(simulation, "traci", SimpleNamespace(
        simulation=sim, vehicle=SimpleNamespace(getIDList=lambda: ()),
        simulationStep=lambda: events.append("step"),
    ))
    monkeypatch.setattr(simulation, "ENABLE_REBALANCE", True)
    monkeypatch.setattr(simulation, "PROFILE_ENABLED", False)
    monkeypatch.setattr(simulation, "TRANSFER_PROFILE_ENABLED", False)
    monkeypatch.setattr(simulation, "init_simulation", lambda *args, **kwargs: None)
    monkeypatch.setattr(simulation, "_exchange_neighbor_batches", lambda comm, peers, outgoing, tick, tag:
                        events.append("ack" if tag == simulation.TRANSFER_TAG+1 else "request") or [])
    monkeypatch.setattr(simulation, "_plan_outbound_transfers", lambda *args: events.append("plan") or ({}, []))
    monkeypatch.setattr(simulation, "sumo_snapshot_v3", lambda *args, **kwargs:
                        events.append("rebalance") or (args[5], args[7]))
    simulation._run_neighbor_simulation({}, {}, {}, {}, 0, comm, None, {})
    assert events == ["step", "ack", "rebalance", "plan", "request"]


def test_active_vehicle_cache_tracks_departures_and_arrivals_without_a_full_scan(monkeypatch):
    from parallel_sumo_open import simulation

    sim = SimpleNamespace(getDepartedIDList=lambda: ("new", "short_trip"),
                          getArrivedIDList=lambda: ("old", "short_trip"),
                          getStartingTeleportIDList=lambda: (), getEndingTeleportIDList=lambda: (),
                          getCollidingVehiclesIDList=lambda: ())
    monkeypatch.setattr(simulation, "traci", SimpleNamespace(simulation=sim))
    active = {"old", "stays"}
    simulation._refresh_active_vehicle_ids(active)
    assert active == {"new", "stays"}


def test_active_vehicle_cache_rescans_after_teleport_or_collision(monkeypatch):
    from parallel_sumo_open import simulation

    sim = SimpleNamespace(getStartingTeleportIDList=lambda: ("jump",))
    monkeypatch.setattr(simulation, "traci", SimpleNamespace(
        simulation=sim, vehicle=SimpleNamespace(getIDList=lambda: ("stays", "reinserted")),
    ))
    active = {"stays", "jump"}
    simulation._refresh_active_vehicle_ids(active)
    assert active == {"stays", "reinserted"}


def test_transfer_only_collection_reads_boundary_candidates(monkeypatch):
    from parallel_sumo_open import simulation

    lanes = {"near": "exit_0", "far": "entry_0"}
    vehicle = SimpleNamespace(
        getLaneID=lambda vid: lanes[vid],
        getSpeed=lambda vid: 4.0,
        getLanePosition=lambda vid: 90.0,
        getRouteIndex=lambda vid: 2,
    )
    monkeypatch.setattr(simulation, "traci", SimpleNamespace(vehicle=vehicle))
    ledger = TransferLedger(boundary_lanes={"near": "exit_0", "far": "exit_0"})

    snapshots = simulation._collect_vehicle_snapshots(["near", "far", "terminal"], ledger=ledger)
    assert [snapshot.vehicle_id for snapshot in snapshots] == ["near"]
    assert snapshots[0].current_edge == "exit"
    assert snapshots[0].route_index == 2


def test_rebalanced_vehicle_snapshot_retains_original_segment_progress(monkeypatch):
    from parallel_sumo_open import simulation

    monkeypatch.setattr(simulation, "get_vehicle_attributes", lambda vid: (
        "loop", 0, 0, 5, "0", "loop_0", 60, 0,
    ))
    snapshots = simulation._collect_vehicle_snapshots(["v"], route_offsets={"v": 2})
    assert snapshots[0].route_index == 2


def test_rebalanced_guard_does_not_wait_for_an_already_passed_repeated_edge(monkeypatch):
    from parallel_sumo_open import simulation

    stops = []
    fake = SimpleNamespace(
        vehicle=SimpleNamespace(getVehicleClass=lambda vid: "passenger", setStop=lambda *a, **kw: stops.append((a,kw))),
        edge=SimpleNamespace(getLaneNumber=lambda edge: 1),
        lane=SimpleNamespace(getAllowed=lambda lane: (), getDisallowed=lambda lane: (),
                             getLength=lambda lane: 100, getLinks=lambda lane: [("next_0",)]),
    )
    monkeypatch.setattr(simulation, "traci", fake)
    ledger = TransferLedger()
    ledger.segment_route_offsets = {"v": 2}
    schedule, _ = simulation._boundary_stop_scheduler(
        {"v": [["loop", "middle", "loop"], ["next"]]}, {"loop": 0, "next": 1}, 0, ledger,
    )
    schedule("v", 0)
    assert len(stops) == 1
    assert "v" not in ledger.deferred_stops


def test_bulk_collection_uses_the_physical_lane_head_and_ignores_removed_ids(monkeypatch):
    from parallel_sumo_open import simulation

    positions = {"head": 90.0, "follower": 80.0, "through": 95.0, "behind": 85.0}
    reads = []
    vehicle = SimpleNamespace(
        getLaneID=lambda vid: pytest.fail("bulk collection must not scan individual lane IDs"),
        getSpeed=lambda vid: reads.append(vid) or 4.0,
        getLanePosition=lambda vid: positions[vid],
        getRouteIndex=lambda vid: 2,
    )
    # Lists are deliberately unsorted. A through vehicle blocks the other lane.
    lane = SimpleNamespace(getLastStepVehicleIDs=lambda lane_id: {
        "exit_0": ("head", "removed", "follower"),
        "other_0": ("through", "behind"),
    }[lane_id])
    monkeypatch.setattr(simulation, "traci", SimpleNamespace(vehicle=vehicle, lane=lane))
    ledger = TransferLedger(boundary_lanes={
        "head": "exit_0", "follower": "exit_0", "behind": "other_0",
    })
    active = ["follower", "head", "behind", "through"] + [f"interior-{i}" for i in range(20)]
    snapshots = simulation._collect_vehicle_snapshots(active, ledger=ledger)
    assert [(row.vehicle_id, row.lane_position) for row in snapshots] == [("head", 90.0)]
    assert reads == ["head"]


def test_bulk_collection_keeps_deferred_stop_vehicles_off_the_boundary(monkeypatch):
    from parallel_sumo_open import simulation

    vehicle = SimpleNamespace(getLaneID=lambda vid: pytest.fail("unexpected per-vehicle scan"))
    lane = SimpleNamespace(getLastStepVehicleIDs=lambda lane_id: ())
    monkeypatch.setattr(simulation, "traci", SimpleNamespace(vehicle=vehicle, lane=lane))
    monkeypatch.setattr(simulation, "get_vehicle_attributes", lambda vid: (
        "entry", 1.0, 2.0, 4.0, "0", "entry_0", 7.0, 1,
    ))
    ledger = TransferLedger(boundary_lanes={"loop": "exit_0"},
                            deferred_stops={"loop": (2, "exit", 0, 99.0)})
    snapshots = simulation._collect_vehicle_snapshots(
        ["loop"] + [f"interior-{i}" for i in range(20)], ledger=ledger,
    )
    assert [(row.vehicle_id, row.current_edge, row.route_index) for row in snapshots] == [("loop", "entry", 1)]


def test_no_sink_preserves_row_count_without_building_rows():
    from parallel_sumo_open import simulation

    snapshot = VehicleSnapshot("v", "edge", 0, 0, 5, "0", "edge_0", 10, 0)
    rows = []
    assert simulation._emit_output_rows([snapshot], TransferLedger(), rows, None, 0, 2) == 1
    assert rows == []


def test_every_step_synchronizes_while_termination_checks_are_batched(monkeypatch):
    from parallel_sumo_open import simulation

    events = []

    class Comm:
        def allreduce(self, value, op):
            events.append(("reduce", value))
            return value

        def Barrier(self):
            events.append(("barrier",))

    monkeypatch.setattr(simulation, "GLOBAL_TERMINATION_CHECK_INTERVAL", 4)
    comm = Comm()
    assert not simulation._all_ranks_finished(comm, 1, 0)
    assert not simulation._all_ranks_finished(comm, 0, 1)
    assert not simulation._all_ranks_finished(comm, 0, 2)
    assert not simulation._all_ranks_finished(comm, 0, 3)
    assert simulation._all_ranks_finished(comm, 0, 4)
    assert events == [("reduce", 1), ("barrier",), ("barrier",), ("barrier",), ("reduce", 0)]


def test_partition_owned_vehicle_ids_excludes_pending_outbound() -> None:
    ledger = TransferLedger()
    ledger.outbound_pending["veh-1"] = PendingTransfer(
        transfer_id=build_transfer_id("veh-1", 1, 0, 1),
        vehicle_id="veh-1",
        from_rank=0,
        to_rank=1,
        transfer_count=1,
        lane_id="edge_b_0",
        lane_position=4.0,
        speed=3.0,
        route_segment=["edge_b"],
        started_step=10.5,
    )

    vehicle_ids = ["veh-1", "veh-2"]

    assert _partition_owned_vehicle_ids(vehicle_ids, ledger) == ["veh-2"]


def test_vehicles_ready_for_output_returns_only_stable_owned_vehicles() -> None:
    ledger = TransferLedger()
    ledger.outbound_pending["veh-1"] = PendingTransfer(
        transfer_id=build_transfer_id("veh-1", 1, 0, 1),
        vehicle_id="veh-1",
        from_rank=0,
        to_rank=1,
        transfer_count=1,
        lane_id="edge_b_0",
        lane_position=4.0,
        speed=3.0,
        route_segment=["edge_b"],
        started_step=10.5,
    )

    assert _vehicles_ready_for_output(["veh-1", "veh-2"], ledger) == ["veh-2"]


def test_drain_acknowledged_transfers_only_finalizes_acknowledged_ids() -> None:
    ledger = TransferLedger()
    pending = PendingTransfer(
        transfer_id=build_transfer_id("veh-1", 1, 0, 1),
        vehicle_id="veh-1",
        from_rank=0,
        to_rank=1,
        transfer_count=1,
        lane_id="edge_b_0",
        lane_position=4.0,
        speed=3.0,
        route_segment=["edge_b"],
        started_step=10.5,
    )
    ledger.outbound_pending["veh-1"] = pending

    completed = _drain_acknowledged_transfers(ledger, [pending.transfer_id])

    assert completed == [pending]
    assert ledger.outbound_pending == {}


def test_stage_sequence_matches_expected_runtime_order() -> None:
    assert _stage_sequence() == [
        "step",
        "collect",
        "plan_transfers",
        "apply_inbound",
        "finalize_outbound",
        "emit_rows",
    ]


def test_drain_completed_legacy_send_requests_keeps_only_active_requests() -> None:
    class DummyRequest:
        def __init__(self, done: bool) -> None:
            self.done = done

        def Test(self) -> bool:
            return self.done

    completed = LegacyPendingSend(
        transfer_id="veh-1:1:0:1",
        vehicle_id="veh-1",
        to_rank=1,
        started_step=10.5,
        request=DummyRequest(done=True),
        payload="payload-1",
    )
    pending = LegacyPendingSend(
        transfer_id="veh-2:1:0:1",
        vehicle_id="veh-2",
        to_rank=1,
        started_step=11.5,
        request=DummyRequest(done=False),
        payload="payload-2",
    )

    remaining = _drain_completed_legacy_send_requests([completed, pending])

    assert remaining == [pending]


def test_raise_if_legacy_send_requests_timed_out_raises() -> None:
    class DummyRequest:
        def Test(self) -> bool:
            return False

    pending = LegacyPendingSend(
        transfer_id="veh-1:1:0:1",
        vehicle_id="veh-1",
        to_rank=1,
        started_step=4.5,
        request=DummyRequest(),
        payload="payload-1",
    )

    try:
        _raise_if_legacy_send_requests_timed_out([pending], current_step=30.0)
    except RuntimeError as exc:
        assert "veh-1" in str(exc)
        assert "transfer_id=veh-1:1:0:1" in str(exc)
    else:
        raise AssertionError("Expected legacy send timeout checker to raise RuntimeError.")


def test_segment_already_on_destination_rank_waits_for_local_arrival(monkeypatch):
    from parallel_sumo_open import simulation

    monkeypatch.setattr(simulation, "_ready_for_segment_transfer", lambda *args: True)
    snapshot = VehicleSnapshot("v", "first", 0.0, 0.0, 2.0, "0", "first_0", 98.0, 0)
    segments = {"v": [["first"], ["last"]]}
    edges = {"first": 0, "last": 1}
    ledger = TransferLedger()

    _, early = _plan_outbound_transfers([snapshot], segments, {"v": 0}, edges, 1, ledger, 4.5, (), {})
    assert early == []
    _, after_arrival = _plan_outbound_transfers(
        [], segments, {"v": 0}, edges, 1, ledger, 5.5, ("v",), {"v": snapshot},
    )
    assert [(payload["vehicle_id"], payload["to_rank"]) for payload in after_arrival] == [("v", 1)]
