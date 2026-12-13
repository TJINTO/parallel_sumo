from __future__ import annotations

from dataclasses import dataclass, field
import logging
import os


logger = logging.getLogger(__name__)
# Let SUMO lower the insertion speed for a leader or an upcoming junction.
TRANSFER_DEPART_SPEED = "max"


@dataclass(frozen=True)
class PendingTransfer:
    transfer_id: str
    vehicle_id: str
    from_rank: int
    to_rank: int
    transfer_count: int
    lane_id: str
    lane_position: float
    speed: float
    route_segment: list[str]
    started_step: float


@dataclass(frozen=True)
class IncomingTransfer:
    transfer_id: str
    vehicle_id: str
    from_rank: int
    to_rank: int
    transfer_count: int
    lane_id: str
    lane_position: float
    speed: float
    route_segment: list[str]


@dataclass
class TransferLedger:
    outbound_pending: dict[str, PendingTransfer] = field(default_factory=dict)
    applied_transfers: set[str] = field(default_factory=set)
    awaiting_insertion: dict[str, IncomingTransfer] = field(default_factory=dict)
    source_holds: set[str] = field(default_factory=set)
    boundary_lanes: dict[str, str] = field(default_factory=dict)
    deferred_stops: dict[str, tuple[int, str, int, float]] = field(default_factory=dict)
    deferred_outbound: dict[str, tuple[PendingTransfer, dict[str, object]]] = field(default_factory=dict)
    handoff_lookahead_seconds: float = 2.0
    segment_route_offsets: dict[str, int] = field(default_factory=dict)
    rebalance_arrivals: list[str] = field(default_factory=list)
    rebalance_departed: set[str] = field(default_factory=set)
    rebalance_routes: dict[tuple[str, ...], str] = field(default_factory=dict)
    rebalance_stats: dict[str, object] = field(default_factory=dict)


def build_transfer_id(vehicle_id: str, transfer_count: int, from_rank: int, to_rank: int) -> str:
    return f"{vehicle_id}:{transfer_count}:{from_rank}:{to_rank}"


def register_outbound_transfer(ledger: TransferLedger, pending: PendingTransfer) -> None:
    if pending.vehicle_id in ledger.outbound_pending:
        raise ValueError(f"Vehicle already has a pending transfer: {pending.vehicle_id}")
    ledger.outbound_pending[pending.vehicle_id] = pending


def should_skip_vehicle_output(ledger: TransferLedger, vehicle_id: str) -> bool:
    return vehicle_id in ledger.outbound_pending


def finalize_outbound_transfer(ledger: TransferLedger, transfer_id: str) -> PendingTransfer:
    for vehicle_id, pending in list(ledger.outbound_pending.items()):
        if pending.transfer_id == transfer_id:
            del ledger.outbound_pending[vehicle_id]
            ledger.source_holds.discard(vehicle_id)
            ledger.segment_route_offsets.pop(vehicle_id, None)
            return pending
    raise KeyError(f"Unknown transfer id: {transfer_id}")


def mark_transfer_applied(ledger: TransferLedger, transfer_id: str) -> None:
    ledger.applied_transfers.add(transfer_id)


def transfer_already_applied(ledger: TransferLedger, transfer_id: str) -> bool:
    return transfer_id in ledger.applied_transfers


def transfer_awaiting_insertion(ledger: TransferLedger, incoming: IncomingTransfer) -> bool:
    queued = ledger.awaiting_insertion.get(incoming.vehicle_id)
    if queued is None:
        return False
    if queued.transfer_id != incoming.transfer_id:
        raise ValueError(f"Conflicting transfers awaiting insertion for vehicle {incoming.vehicle_id}")
    return True


def confirm_incoming_insertions(ledger: TransferLedger, traci_module) -> list[IncomingTransfer]:
    if not ledger.awaiting_insertion:
        return []
    inserted = []
    for vehicle_id in traci_module.simulation.getDepartedIDList():
        incoming = ledger.awaiting_insertion.pop(vehicle_id, None)
        if incoming is not None:
            ledger.segment_route_offsets.pop(vehicle_id, None)
            mark_transfer_applied(ledger, incoming.transfer_id)
            inserted.append(incoming)
    if ledger.awaiting_insertion:
        waiting = set(traci_module.simulation.getPendingVehicles())
        discarded = ledger.awaiting_insertion.keys() - waiting
        if discarded:
            vehicle_id = min(discarded)
            transfer = ledger.awaiting_insertion[vehicle_id]
            raise RuntimeError(f"SUMO discarded transfer {transfer.transfer_id} before insertion")
    return inserted


def _should_trace_vehicle(vehicle_id: str) -> bool:
    trace_vehicle_id = os.environ.get("PARALLEL_SUMO_TRACE_VEHICLE", "")
    return bool(trace_vehicle_id) and vehicle_id == trace_vehicle_id


def build_outbound_message_payload(
    transfer_id: str,
    vehicle_id: str,
    from_rank: int,
    to_rank: int,
    transfer_count: int,
    lane_id: str,
    lane_position: float,
    speed: float,
    route_segment: list[str],
) -> dict[str, object]:
    return {
        "kind": "transfer",
        "transfer_id": transfer_id,
        "vehicle_id": vehicle_id,
        "from_rank": from_rank,
        "to_rank": to_rank,
        "transfer_count": transfer_count,
        "lane_id": lane_id,
        "lane_position": lane_position,
        "speed": speed,
        "route_segment": list(route_segment),
    }


def build_outbound_message(
    vehicle_id: str,
    from_rank: int,
    to_rank: int,
    transfer_count: int,
    lane_id: str,
    lane_position: float,
    speed: float,
    route_segment: list[str],
    step: float,
) -> tuple[PendingTransfer, dict[str, object]]:
    pending = PendingTransfer(
        transfer_id=build_transfer_id(vehicle_id, transfer_count, from_rank, to_rank),
        vehicle_id=vehicle_id,
        from_rank=from_rank,
        to_rank=to_rank,
        transfer_count=transfer_count,
        lane_id=lane_id,
        lane_position=lane_position,
        speed=speed,
        route_segment=list(route_segment),
        started_step=step,
    )
    payload = build_outbound_message_payload(
        transfer_id=pending.transfer_id,
        vehicle_id=pending.vehicle_id,
        from_rank=pending.from_rank,
        to_rank=pending.to_rank,
        transfer_count=pending.transfer_count,
        lane_id=pending.lane_id,
        lane_position=pending.lane_position,
        speed=pending.speed,
        route_segment=pending.route_segment,
    )
    return pending, payload


def validate_incoming_transfer(
    incoming: IncomingTransfer,
    vehicle_route_info: dict[str, list[list[str]]],
    edges_of_partitions: dict[str, int],
) -> None:
    if incoming.vehicle_id not in vehicle_route_info:
        raise ValueError(f"Unknown vehicle in transfer: {incoming.vehicle_id}")
    if incoming.transfer_count <= 0:
        raise ValueError("transfer_count must reference the next route segment")

    route_segments = vehicle_route_info[incoming.vehicle_id]
    if incoming.transfer_count >= len(route_segments):
        raise ValueError("transfer_count exceeds available route segments")

    expected_segment = route_segments[incoming.transfer_count]
    if incoming.route_segment != expected_segment:
        raise ValueError("transfer_count does not match the next route segment")

    # Short boundary edges may be appended to the preceding segment during preparation.
    if not expected_segment or edges_of_partitions.get(expected_segment[0]) != incoming.to_rank:
        raise ValueError("route segment starts outside the destination partition")

    if incoming.lane_position < 0:
        raise ValueError("lane_position must be non-negative")


def apply_incoming_transfer(
    ledger: TransferLedger,
    incoming: IncomingTransfer,
    vehicle_route_info: dict[str, list[list[str]]],
    edges_of_partitions: dict[str, int],
    traci_module,
) -> bool:
    if transfer_already_applied(ledger, incoming.transfer_id) or transfer_awaiting_insertion(ledger, incoming):
        return False

    validate_incoming_transfer(incoming, vehicle_route_info, edges_of_partitions)

    route_id = f"{incoming.vehicle_id}_{incoming.transfer_count}"
    if _should_trace_vehicle(incoming.vehicle_id):
        logger.info(
            "TRACE transfer apply vehicle=%s transfer_id=%s before_route_check",
            incoming.vehicle_id,
            incoming.transfer_id,
        )
    if _should_trace_vehicle(incoming.vehicle_id):
        logger.info(
            "TRACE transfer apply vehicle=%s transfer_id=%s before_route_add route_id=%s",
            incoming.vehicle_id,
            incoming.transfer_id,
            route_id,
        )
    traci_module.route.add(route_id, incoming.route_segment)
    if _should_trace_vehicle(incoming.vehicle_id):
        logger.info(
            "TRACE transfer apply vehicle=%s transfer_id=%s after_route_add route_id=%s",
            incoming.vehicle_id,
            incoming.transfer_id,
            route_id,
        )
    if _should_trace_vehicle(incoming.vehicle_id):
        logger.info(
            "TRACE transfer apply vehicle=%s transfer_id=%s before_vehicle_add",
            incoming.vehicle_id,
            incoming.transfer_id,
        )
    try:
        traci_module.vehicle.add(
            incoming.vehicle_id,
            routeID=route_id,
            depart="now",
            departPos=0.0,
            departLane="allowed",
            departSpeed=TRANSFER_DEPART_SPEED,
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to add incoming vehicle on destination rank: {incoming.vehicle_id}"
        ) from exc
    if _should_trace_vehicle(incoming.vehicle_id):
        logger.info(
            "TRACE transfer apply vehicle=%s transfer_id=%s after_vehicle_add",
            incoming.vehicle_id,
            incoming.transfer_id,
        )
    ledger.awaiting_insertion[incoming.vehicle_id] = incoming
    return True


def pending_transfer_timed_out(
    pending: PendingTransfer,
    current_step: float,
    timeout_steps: float,
) -> bool:
    return (current_step - pending.started_step) > timeout_steps
