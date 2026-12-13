from unittest.mock import Mock

from parallel_sumo_open.transfer import (
    IncomingTransfer,
    PendingTransfer,
    TransferLedger,
    apply_incoming_transfer,
    build_outbound_message,
    build_outbound_message_payload,
    build_transfer_id,
    finalize_outbound_transfer,
    mark_transfer_applied,
    pending_transfer_timed_out,
    register_outbound_transfer,
    should_skip_vehicle_output,
    transfer_already_applied,
    validate_incoming_transfer,
)


def test_register_outbound_transfer_marks_vehicle_pending() -> None:
    ledger = TransferLedger()
    pending = PendingTransfer(
        transfer_id=build_transfer_id("veh-1", 0, 0, 1),
        vehicle_id="veh-1",
        from_rank=0,
        to_rank=1,
        transfer_count=1,
        lane_id="edge_b_0",
        lane_position=17.5,
        speed=8.0,
        route_segment=["edge_b", "edge_c"],
        started_step=12.5,
    )

    register_outbound_transfer(ledger, pending)

    assert ledger.outbound_pending["veh-1"] == pending
    assert should_skip_vehicle_output(ledger, "veh-1") is True


def test_register_outbound_transfer_rejects_duplicate_vehicle() -> None:
    ledger = TransferLedger()
    pending = PendingTransfer(
        transfer_id=build_transfer_id("veh-1", 0, 0, 1),
        vehicle_id="veh-1",
        from_rank=0,
        to_rank=1,
        transfer_count=1,
        lane_id="edge_b_0",
        lane_position=17.5,
        speed=8.0,
        route_segment=["edge_b", "edge_c"],
        started_step=12.5,
    )

    register_outbound_transfer(ledger, pending)

    try:
        register_outbound_transfer(ledger, pending)
    except ValueError as exc:
        assert "veh-1" in str(exc)
    else:
        raise AssertionError("Expected duplicate outbound transfer registration to fail.")


def test_finalize_outbound_transfer_removes_pending_vehicle() -> None:
    ledger = TransferLedger()
    pending = PendingTransfer(
        transfer_id=build_transfer_id("veh-1", 0, 0, 1),
        vehicle_id="veh-1",
        from_rank=0,
        to_rank=1,
        transfer_count=1,
        lane_id="edge_b_0",
        lane_position=17.5,
        speed=8.0,
        route_segment=["edge_b", "edge_c"],
        started_step=12.5,
    )
    register_outbound_transfer(ledger, pending)

    result = finalize_outbound_transfer(ledger, pending.transfer_id)

    assert result == pending
    assert ledger.outbound_pending == {}


def test_mark_transfer_applied_is_idempotent() -> None:
    ledger = TransferLedger()
    transfer_id = build_transfer_id("veh-1", 0, 0, 1)

    mark_transfer_applied(ledger, transfer_id)
    mark_transfer_applied(ledger, transfer_id)

    assert transfer_already_applied(ledger, transfer_id) is True
    assert ledger.applied_transfers == {transfer_id}


def test_build_outbound_message_payload_sets_transfer_kind() -> None:
    payload = build_outbound_message_payload(
        transfer_id="veh-1:1:0:1",
        vehicle_id="veh-1",
        from_rank=0,
        to_rank=1,
        transfer_count=1,
        lane_id="edge_b_0",
        lane_position=4.0,
        speed=3.0,
        route_segment=["edge_b"],
    )

    assert payload["kind"] == "transfer"
    assert payload["vehicle_id"] == "veh-1"


def test_build_outbound_message_returns_pending_and_payload() -> None:
    pending, payload = build_outbound_message(
        vehicle_id="veh-1",
        from_rank=0,
        to_rank=1,
        transfer_count=1,
        lane_id="edge_b_0",
        lane_position=17.5,
        speed=8.0,
        route_segment=["edge_b", "edge_c"],
        step=12.5,
    )

    assert pending.transfer_id == "veh-1:1:0:1"
    assert payload["kind"] == "transfer"
    assert payload["transfer_id"] == pending.transfer_id
    assert payload["route_segment"] == ["edge_b", "edge_c"]


def test_validate_incoming_transfer_rejects_wrong_next_segment() -> None:
    incoming = IncomingTransfer(
        transfer_id="veh-1:0:0:1",
        vehicle_id="veh-1",
        from_rank=0,
        to_rank=1,
        transfer_count=2,
        lane_id="edge_x_0",
        lane_position=5.0,
        speed=4.0,
        route_segment=["edge_x", "edge_y"],
    )
    vehicle_route_info = {"veh-1": [["edge_a"], ["edge_b"], ["edge_c"]]}

    try:
        validate_incoming_transfer(incoming, vehicle_route_info, {"edge_x": 1})
    except ValueError as exc:
        assert "transfer_count" in str(exc)
    else:
        raise AssertionError("Expected transfer_count validation failure.")


def test_validate_incoming_transfer_rejects_wrong_partition_edge() -> None:
    incoming = IncomingTransfer(
        transfer_id="veh-1:0:0:1",
        vehicle_id="veh-1",
        from_rank=0,
        to_rank=1,
        transfer_count=1,
        lane_id="edge_c_0",
        lane_position=5.0,
        speed=4.0,
        route_segment=["edge_c"],
    )
    vehicle_route_info = {"veh-1": [["edge_a"], ["edge_c"]]}

    try:
        validate_incoming_transfer(incoming, vehicle_route_info, {"edge_c": 0})
    except ValueError as exc:
        assert "partition" in str(exc)
    else:
        raise AssertionError("Expected route ownership validation failure.")


def test_validate_incoming_transfer_accepts_expected_segment() -> None:
    incoming = IncomingTransfer(
        transfer_id="veh-1:0:0:1",
        vehicle_id="veh-1",
        from_rank=0,
        to_rank=1,
        transfer_count=1,
        lane_id="edge_b_0",
        lane_position=5.0,
        speed=4.0,
        route_segment=["edge_b"],
    )
    vehicle_route_info = {"veh-1": [["edge_a"], ["edge_b"]]}

    validate_incoming_transfer(incoming, vehicle_route_info, {"edge_b": 1})


def test_validate_incoming_transfer_accepts_segment_extended_past_partition_boundary():
    incoming = IncomingTransfer(
        transfer_id="veh-1:1:0:1", vehicle_id="veh-1", from_rank=0, to_rank=1,
        transfer_count=1, lane_id="edge_a_0", lane_position=5.0, speed=4.0,
        route_segment=["edge_b", "edge_c"],
    )
    routes = {"veh-1": [["edge_a"], ["edge_b", "edge_c"]]}
    validate_incoming_transfer(incoming, routes, {"edge_b": 1, "edge_c": 0})


def test_apply_incoming_transfer_is_idempotent_for_duplicate_transfer_id() -> None:
    ledger = TransferLedger()
    traci_module = Mock()
    traci_module.vehicle.getIDList.return_value = []
    traci_module.route.getIDList.return_value = []
    incoming = IncomingTransfer(
        transfer_id="veh-1:0:0:1",
        vehicle_id="veh-1",
        from_rank=0,
        to_rank=1,
        transfer_count=1,
        lane_id="edge_b_0",
        lane_position=5.0,
        speed=4.0,
        route_segment=["edge_b"],
    )
    vehicle_route_info = {"veh-1": [["edge_a"], ["edge_b"]]}
    edges_of_partitions = {"edge_b": 1}

    assert apply_incoming_transfer(ledger, incoming, vehicle_route_info, edges_of_partitions, traci_module) is True
    assert apply_incoming_transfer(ledger, incoming, vehicle_route_info, edges_of_partitions, traci_module) is False
    traci_module.vehicle.add.assert_called_once()
    _, kwargs = traci_module.vehicle.add.call_args
    assert kwargs["departPos"] == 0.0
    assert kwargs["departLane"] == "allowed"


def test_apply_incoming_transfer_rejects_conflicting_local_vehicle() -> None:
    ledger = TransferLedger()
    traci_module = Mock()
    traci_module.vehicle.getIDList.return_value = []
    traci_module.route.getIDList.return_value = []
    traci_module.vehicle.add.side_effect = RuntimeError("duplicate id")
    incoming = IncomingTransfer(
        transfer_id="veh-1:0:0:1",
        vehicle_id="veh-1",
        from_rank=0,
        to_rank=1,
        transfer_count=1,
        lane_id="edge_b_0",
        lane_position=5.0,
        speed=4.0,
        route_segment=["edge_b"],
    )
    vehicle_route_info = {"veh-1": [["edge_a"], ["edge_b"]]}
    edges_of_partitions = {"edge_b": 1}

    try:
        apply_incoming_transfer(ledger, incoming, vehicle_route_info, edges_of_partitions, traci_module)
    except RuntimeError as exc:
        assert "veh-1" in str(exc)
        assert "destination rank" in str(exc)
    else:
        raise AssertionError("Expected conflicting local ownership to raise RuntimeError.")


def test_pending_transfer_timed_out_after_threshold() -> None:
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
        started_step=10.0,
    )

    assert pending_transfer_timed_out(pending, current_step=25.5, timeout_steps=10.0) is True
    assert pending_transfer_timed_out(pending, current_step=19.5, timeout_steps=10.0) is False
