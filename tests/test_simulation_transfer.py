from types import SimpleNamespace

import pytest

from parallel_sumo_open.dynamic import _should_skip_rebalance_vehicle
from parallel_sumo_open.simulation import (
    VehicleSnapshot,
    _apply_reference_legacy_incoming_transfer,
    _build_reference_legacy_transfer_payload,
    _finalize_completed_transfers,
    _handle_incoming_transfer,
    _ready_for_segment_transfer,
    _should_emit_vehicle_row,
    _should_finalize_pending_ack,
    _update_vehicle_data_reference_legacy,
    _validate_reference_legacy_transfer_payload,
)
from parallel_sumo_open.transfer import (
    IncomingTransfer, PendingTransfer, TransferLedger, build_transfer_id, confirm_incoming_insertions,
)


def test_source_cleanup_preserves_other_arrivals_flushed_by_sumo(monkeypatch) -> None:
    from parallel_sumo_open import simulation

    arrived = ["already_seen"]

    def remove(vehID):
        arrived.extend((vehID, "teleported_follower"))

    monkeypatch.setattr(simulation, "traci", SimpleNamespace(
        vehicle=SimpleNamespace(getIDList=lambda: ("held_leader",), remove=remove),
        simulation=SimpleNamespace(getArrivedIDList=lambda: tuple(arrived)),
    ))
    completed = PendingTransfer("t", "held_leader", 0, 1, 1, "edge_0", 120, 0, ["next"], 12)

    assert _finalize_completed_transfers([completed], 14, ("already_seen",)) == ("teleported_follower",)


def test_source_cleanup_updates_a_supplied_active_cache_without_rescanning(monkeypatch) -> None:
    from parallel_sumo_open import simulation

    monkeypatch.setattr(simulation, "traci", SimpleNamespace(
        vehicle=SimpleNamespace(remove=lambda **kwargs: None),
        simulation=SimpleNamespace(getArrivedIDList=lambda: ("held", "late")),
    ))
    active = {"held", "stays", "late"}
    completed = PendingTransfer("t", "held", 0, 1, 1, "edge_0", 120, 0, ["next"], 12)
    assert _finalize_completed_transfers([completed], 14, (), active_vehicle_ids=active) == ("late",)
    assert active == {"stays"}


def test_should_emit_vehicle_row_skips_pending_vehicle() -> None:
    ledger = TransferLedger()
    pending = PendingTransfer(
        transfer_id=build_transfer_id("veh-1", 0, 0, 1),
        vehicle_id="veh-1",
        from_rank=0,
        to_rank=1,
        transfer_count=1,
        lane_id="edge_b_0",
        lane_position=5.0,
        speed=4.0,
        route_segment=["edge_b"],
        started_step=8.5,
    )
    ledger.outbound_pending["veh-1"] = pending

    assert _should_emit_vehicle_row(ledger, "veh-1") is False
    assert _should_emit_vehicle_row(ledger, "veh-2") is True


def test_should_finalize_pending_ack_matches_transfer_id() -> None:
    ledger = TransferLedger()
    pending = PendingTransfer(
        transfer_id=build_transfer_id("veh-1", 0, 0, 1),
        vehicle_id="veh-1",
        from_rank=0,
        to_rank=1,
        transfer_count=1,
        lane_id="edge_b_0",
        lane_position=5.0,
        speed=4.0,
        route_segment=["edge_b"],
        started_step=8.5,
    )
    ledger.outbound_pending["veh-1"] = pending

    assert _should_finalize_pending_ack(ledger, pending.transfer_id) is True
    assert _should_finalize_pending_ack(ledger, "veh-1:9:0:1") is False


def test_handle_incoming_transfer_acks_duplicates_only_after_insertion() -> None:
    class DummyVehicle:
        def __init__(self) -> None:
            self.ids = []

        def getIDList(self):
            return list(self.ids)

        def add(self, vehicle_id, **kwargs):
            if vehicle_id not in self.ids:
                self.ids.append(vehicle_id)

    class DummyRoute:
        def __init__(self) -> None:
            self.ids = []

        def getIDList(self):
            return list(self.ids)

        def add(self, route_id, route_segment):
            if route_id not in self.ids:
                self.ids.append(route_id)

    class DummyTraci:
        def __init__(self) -> None:
            self.vehicle = DummyVehicle()
            self.route = DummyRoute()
            self.simulation = SimpleNamespace(
                getDepartedIDList=lambda: (),
                getPendingVehicles=lambda: ("veh-1",),
            )

    ledger = TransferLedger()
    traci_module = DummyTraci()
    incoming_payload = {
        "kind": "transfer",
        "transfer_id": "veh-1:0:0:1",
        "vehicle_id": "veh-1",
        "from_rank": 0,
        "to_rank": 1,
        "transfer_count": 1,
        "lane_id": "edge_b_0",
        "lane_position": 5.0,
        "speed": 4.0,
        "route_segment": ["edge_b"],
    }
    vehicle_route_info = {"veh-1": [["edge_a"], ["edge_b"]]}
    edges_of_partitions = {"edge_b": 1}

    route_cache = {}
    first = _handle_incoming_transfer(
        ledger,
        incoming_payload,
        vehicle_route_info,
        edges_of_partitions,
        traci_module,
        route_cache,
    )
    second = _handle_incoming_transfer(
        ledger,
        incoming_payload,
        vehicle_route_info,
        edges_of_partitions,
        traci_module,
        route_cache,
    )

    assert first is None
    assert second is None
    assert confirm_incoming_insertions(ledger, traci_module) == []
    traci_module.simulation.getDepartedIDList = lambda: ("veh-1",)
    assert [x.vehicle_id for x in confirm_incoming_insertions(ledger, traci_module)] == ["veh-1"]
    assert _handle_incoming_transfer(
        ledger, incoming_payload, vehicle_route_info, edges_of_partitions, traci_module, route_cache,
    ) == {"kind": "ack", "transfer_id": "veh-1:0:0:1"}


def test_discarded_insertion_is_reported_without_ack() -> None:
    incoming = IncomingTransfer("v:1:0:1", "v", 0, 1, 1, "edge_a_0", 5.0, 4.0, ["edge_b"])
    ledger = TransferLedger(awaiting_insertion={"v": incoming})
    traci = SimpleNamespace(simulation=SimpleNamespace(getDepartedIDList=lambda: (), getPendingVehicles=lambda: ()))

    with pytest.raises(RuntimeError, match="discarded transfer v:1:0:1"):
        confirm_incoming_insertions(ledger, traci)
    assert not ledger.applied_transfers


def test_should_skip_rebalance_vehicle_when_transfer_pending() -> None:
    ledger = TransferLedger()
    ledger.outbound_pending["veh-1"] = PendingTransfer(
        transfer_id=build_transfer_id("veh-1", 0, 0, 1),
        vehicle_id="veh-1",
        from_rank=0,
        to_rank=1,
        transfer_count=1,
        lane_id="edge_b_0",
        lane_position=5.0,
        speed=4.0,
        route_segment=["edge_b"],
        started_step=4.5,
    )

    assert _should_skip_rebalance_vehicle(ledger, "veh-1") is True
    assert _should_skip_rebalance_vehicle(ledger, "veh-2") is False


def test_build_reference_legacy_transfer_payload_sets_identity_fields() -> None:
    payload = _build_reference_legacy_transfer_payload(
        vehicle_id="veh-1",
        from_rank=0,
        to_rank=1,
        speed=4.0,
        lane_position=5.0,
        lane_id="edge_b_0",
        transfer_count=1,
    )

    assert payload["kind"] == "transfer"
    assert payload["transfer_id"] == "veh-1:1:0:1"
    assert payload["to_rank"] == 1


def test_validate_reference_legacy_transfer_payload_rejects_wrong_rank() -> None:
    payload = _build_reference_legacy_transfer_payload(
        vehicle_id="veh-1",
        from_rank=0,
        to_rank=0,
        speed=4.0,
        lane_position=5.0,
        lane_id="edge_b_0",
        transfer_count=1,
    )

    try:
        _validate_reference_legacy_transfer_payload(
            payload,
            {"veh-1": [["edge_a"], ["edge_b"]]},
            {"edge_b": 1},
            rank=1,
        )
    except ValueError as exc:
        assert "to_rank" in str(exc)
    else:
        raise AssertionError("Expected wrong-rank payload validation to fail.")


def test_apply_reference_legacy_incoming_transfer_is_idempotent(monkeypatch) -> None:
    class DummyLane:
        def __init__(self) -> None:
            self.vehicle_ids = []

        def getLastStepVehicleIDs(self, lane_id):
            return list(self.vehicle_ids)

    class DummyVehicle:
        def __init__(self) -> None:
            self.add_calls = []

        def getLanePosition(self, vehicle_id):
            return 0.0

        def add(self, vehicle_id, **kwargs):
            self.add_calls.append((vehicle_id, kwargs))

    class DummyRoute:
        def __init__(self) -> None:
            self.add_calls = []

        def add(self, route_id, route_edges):
            self.add_calls.append((route_id, list(route_edges)))

    class DummyTraci:
        def __init__(self) -> None:
            self.vehicle = DummyVehicle()
            self.route = DummyRoute()
            self.lane = DummyLane()

    import parallel_sumo_open.simulation as simulation_module

    dummy_traci = DummyTraci()
    monkeypatch.setattr(simulation_module, "traci", dummy_traci)

    payload = _build_reference_legacy_transfer_payload(
        vehicle_id="veh-1",
        from_rank=0,
        to_rank=1,
        speed=4.0,
        lane_position=5.0,
        lane_id="edge_b_0",
        transfer_count=1,
    )
    ledger = TransferLedger()
    vehicle_route_info = {"veh-1": [["edge_a"], ["edge_b"]]}
    edges_of_partitions = {"edge_b": 1}

    assert _apply_reference_legacy_incoming_transfer(
        payload,
        vehicle_route_info,
        edges_of_partitions,
        rank=1,
        ledger=ledger,
        route_cache={},
    ) is True
    assert _apply_reference_legacy_incoming_transfer(
        payload,
        vehicle_route_info,
        edges_of_partitions,
        rank=1,
        ledger=ledger,
        route_cache={},
    ) is False
    assert len(dummy_traci.route.add_calls) == 1
    assert len(dummy_traci.vehicle.add_calls) == 1


def test_update_vehicle_data_reference_legacy_restarts_from_segment_entry(monkeypatch) -> None:
    class DummyLane:
        def getLastStepVehicleIDs(self, lane_id):
            return []

    class DummyVehicle:
        def __init__(self) -> None:
            self.add_calls = []

        def getLanePosition(self, vehicle_id):
            return 0.0

        def add(self, vehicle_id, **kwargs):
            self.add_calls.append((vehicle_id, kwargs))

    class DummyRoute:
        def __init__(self) -> None:
            self.add_calls = []

        def add(self, route_id, route_edges):
            self.add_calls.append((route_id, list(route_edges)))

    class DummyTraci:
        def __init__(self) -> None:
            self.vehicle = DummyVehicle()
            self.route = DummyRoute()
            self.lane = DummyLane()

    import parallel_sumo_open.simulation as simulation_module

    dummy_traci = DummyTraci()
    monkeypatch.setattr(simulation_module, "traci", dummy_traci)

    _update_vehicle_data_reference_legacy(
        {
            "vehicle_id": "veh-1",
            "speed": 7.5,
            "transfer_count": 1,
            "lane_position": 88.0,
            "lane_id": "edge_a_0",
        },
        {"veh-1": [["edge_a"], ["edge_b", "edge_c"]]},
        {},
        dummy_traci,
    )

    assert dummy_traci.route.add_calls == [("segment_route_0", ["edge_b", "edge_c"])]
    assert len(dummy_traci.vehicle.add_calls) == 1
    _, kwargs = dummy_traci.vehicle.add_calls[0]
    assert kwargs["routeID"] == "segment_route_0"
    assert kwargs["departPos"] == 0.0
    assert kwargs["departLane"] == "allowed"


def test_update_vehicle_data_reference_legacy_reuses_cached_route(monkeypatch) -> None:
    class DummyLane:
        def getLastStepVehicleIDs(self, lane_id):
            return []

    class DummyVehicle:
        def __init__(self) -> None:
            self.add_calls = []

        def getLanePosition(self, vehicle_id):
            return 0.0

        def add(self, vehicle_id, **kwargs):
            self.add_calls.append((vehicle_id, kwargs))

    class DummyRoute:
        def __init__(self) -> None:
            self.add_calls = []

        def add(self, route_id, route_edges):
            self.add_calls.append((route_id, list(route_edges)))

    class DummyTraci:
        def __init__(self) -> None:
            self.vehicle = DummyVehicle()
            self.route = DummyRoute()
            self.lane = DummyLane()

    import parallel_sumo_open.simulation as simulation_module

    dummy_traci = DummyTraci()
    monkeypatch.setattr(simulation_module, "traci", dummy_traci)
    route_cache = {}
    vehicle_route_info = {
        "veh-1": [["edge_a"], ["edge_b", "edge_c"]],
        "veh-2": [["edge_x"], ["edge_b", "edge_c"]],
    }

    _update_vehicle_data_reference_legacy(
        {"vehicle_id": "veh-1", "speed": 7.5, "transfer_count": 1, "lane_position": 88.0, "lane_id": "edge_a_0"},
        vehicle_route_info,
        route_cache,
        dummy_traci,
    )
    _update_vehicle_data_reference_legacy(
        {"vehicle_id": "veh-2", "speed": 6.0, "transfer_count": 1, "lane_position": 72.0, "lane_id": "edge_x_0"},
        vehicle_route_info,
        route_cache,
        dummy_traci,
    )

    assert dummy_traci.route.add_calls == [("segment_route_0", ["edge_b", "edge_c"])]
    assert len(dummy_traci.vehicle.add_calls) == 2


def test_ready_for_segment_transfer_waits_until_near_segment_exit(monkeypatch) -> None:
    import parallel_sumo_open.simulation as simulation_module

    class DummyLane:
        @staticmethod
        def getLength(lane_id):
            return 100.0

    monkeypatch.setattr(simulation_module.traci, "lane", DummyLane())

    far_from_exit = VehicleSnapshot(
        vehicle_id="veh-1",
        current_edge="edge_b",
        pos_x=0.0,
        pos_y=0.0,
        speed=5.0,
        lane_index="0",
        lane_id="edge_b_0",
        lane_position=20.0,
        route_index=1,
    )
    near_exit = VehicleSnapshot(
        vehicle_id="veh-1",
        current_edge="edge_b",
        pos_x=0.0,
        pos_y=0.0,
        speed=5.0,
        lane_index="0",
        lane_id="edge_b_0",
        lane_position=96.0,
        route_index=1,
    )

    assert _ready_for_segment_transfer(far_from_exit, ["edge_a", "edge_b"]) is False
    assert _ready_for_segment_transfer(near_exit, ["edge_a", "edge_b"]) is True
