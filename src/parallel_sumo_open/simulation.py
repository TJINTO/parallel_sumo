import logging
import json
import os
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter, thread_time
from typing import Optional, Union
import xml.etree.ElementTree as ET
from zlib import crc32

import libsumo as traci
from mpi4py import MPI

from .dynamic import TRANSFER_TAG, init_simulation, sumo_snapshot_v3
from .routing import segment_vehicle_options
from .transfer import (
    TRANSFER_DEPART_SPEED,
    IncomingTransfer,
    PendingTransfer,
    TransferLedger,
    build_transfer_id,
    build_outbound_message,
    confirm_incoming_insertions,
    finalize_outbound_transfer,
    register_outbound_transfer,
    should_skip_vehicle_output,
    transfer_already_applied,
    transfer_awaiting_insertion,
    validate_incoming_transfer,
)


logger = logging.getLogger(__name__)
ROW_FLUSH_INTERVAL = 10000
LEGACY_SEND_TIMEOUT_STEPS = 20.0
GLOBAL_TERMINATION_CHECK_INTERVAL = max(1, int(os.environ.get("PARALLEL_SUMO_TERMINATION_CHECK_INTERVAL", "16") or "16"))
TRACE_ENABLED = os.environ.get("PARALLEL_SUMO_TRACE", "").lower() in {"1", "true", "yes", "on"}
PROFILE_ENABLED = os.environ.get("PARALLEL_SUMO_PHASE_PROFILE", "").lower() in {"1", "true", "yes", "on"}
ENABLE_REBALANCE = os.environ.get("PARALLEL_SUMO_ENABLE_REBALANCE", "").lower() in {"1", "true", "yes", "on"}
RUNTIME_MODE = os.environ.get("PARALLEL_SUMO_RUNTIME_MODE", "neighbor_sync").lower()
TRANSFER_PROFILE_ENABLED = os.environ.get("PARALLEL_SUMO_TRANSFER_PROFILE", "").lower() in {"1", "true", "yes", "on"}
TRANSFER_PROFILE_WINDOW_STEPS = int(os.environ.get("PARALLEL_SUMO_TRANSFER_PROFILE_WINDOW_STEPS", "100") or "100")
TRACE_WATCH_START = float(os.environ.get("PARALLEL_SUMO_TRACE_WATCH_START", "-1"))
TRACE_WATCH_END = float(os.environ.get("PARALLEL_SUMO_TRACE_WATCH_END", "-1"))
TRACE_VEHICLE_ID = os.environ.get("PARALLEL_SUMO_TRACE_VEHICLE", "")


@dataclass(frozen=True)
class VehicleSnapshot:
    vehicle_id: str
    current_edge: str
    pos_x: float
    pos_y: float
    speed: float
    lane_index: str
    lane_id: str
    lane_position: float
    route_index: int


@dataclass(frozen=True)
class LegacyPendingSend:
    transfer_id: str
    vehicle_id: str
    to_rank: int
    started_step: float
    request: object
    payload: str


@dataclass
class PhaseProfile:
    totals: dict[str, float]
    iterations: int = 0


@dataclass
class TransferProfile:
    sent_total: int = 0
    applied_total: int = 0
    acked_total: int = 0
    pending_peak: int = 0
    window_sent: int = 0
    window_applied: int = 0
    window_acked: int = 0
    window_start_step: float = 0.5
    window_started_at: float = 0.0


def _new_phase_profile() -> PhaseProfile:
    return PhaseProfile(
        totals={
            "step": 0.0,
            "freeze_cleanup": 0.0,
            "vehicle_loop": 0.0,
            "inbound": 0.0,
            "pending_finalize": 0.0,
            "sync": 0.0,
            "rebalance": 0.0,
        }
    )


def _new_transfer_profile(start_step: float) -> TransferProfile:
    return TransferProfile(
        window_start_step=start_step,
        window_started_at=perf_counter(),
    )


def _profile_add(profile: PhaseProfile, phase: str, started_at: float) -> None:
    if PROFILE_ENABLED:
        profile.totals[phase] += perf_counter() - started_at


def _log_phase_profile(rank: int, profile: PhaseProfile, runtime_label: str) -> None:
    if not PROFILE_ENABLED:
        return
    total_profiled = sum(profile.totals.values())
    logger.info(
        "PROFILE runtime=%s rank=%s iterations=%s total=%.6f phases=%s",
        runtime_label,
        rank,
        profile.iterations,
        total_profiled,
        {
            phase: {
                "seconds": round(seconds, 6),
                "share": round((seconds / total_profiled), 4) if total_profiled else 0.0,
            }
            for phase, seconds in profile.totals.items()
        },
    )


def _update_transfer_pending_peak(profile: TransferProfile, pending_count: int) -> None:
    if TRANSFER_PROFILE_ENABLED:
        profile.pending_peak = max(profile.pending_peak, pending_count)


def _record_transfer_sent(profile: TransferProfile) -> None:
    if TRANSFER_PROFILE_ENABLED:
        profile.sent_total += 1
        profile.window_sent += 1


def _record_transfer_applied(profile: TransferProfile) -> None:
    if TRANSFER_PROFILE_ENABLED:
        profile.applied_total += 1
        profile.window_applied += 1


def _record_transfer_acked(profile: TransferProfile, ack_count: int) -> None:
    if TRANSFER_PROFILE_ENABLED:
        profile.acked_total += ack_count
        profile.window_acked += ack_count


def _maybe_log_transfer_window(
    rank: int,
    comm,
    profile: TransferProfile,
    step: float,
    pending_count: int,
) -> None:
    if not TRANSFER_PROFILE_ENABLED:
        return
    if TRANSFER_PROFILE_WINDOW_STEPS <= 0:
        return
    steps_in_window = int(step - profile.window_start_step + 1.0)
    if steps_in_window < TRANSFER_PROFILE_WINDOW_STEPS:
        return

    window_elapsed = perf_counter() - profile.window_started_at
    local_payload = {
        "rank": rank,
        "sent": profile.window_sent,
        "applied": profile.window_applied,
        "acked": profile.window_acked,
        "pending": pending_count,
        "seconds": window_elapsed,
    }
    gathered = comm.gather(local_payload, root=0)
    if rank == 0:
        total_sent = sum(item["sent"] for item in gathered)
        total_applied = sum(item["applied"] for item in gathered)
        total_acked = sum(item["acked"] for item in gathered)
        max_pending = max(item["pending"] for item in gathered)
        max_seconds = max(item["seconds"] for item in gathered)
        logger.info(
            "TRANSFER_WINDOW runtime=reference_legacy steps=%.1f-%.1f total_sent=%s total_applied=%s total_acked=%s max_pending=%s max_rank_seconds=%.6f details=%s",
            profile.window_start_step,
            step,
            total_sent,
            total_applied,
            total_acked,
            max_pending,
            max_seconds,
            gathered,
        )

    profile.window_sent = 0
    profile.window_applied = 0
    profile.window_acked = 0
    profile.window_start_step = step + 1.0
    profile.window_started_at = perf_counter()


def _log_transfer_profile(rank: int, comm, profile: TransferProfile, pending_count: int) -> None:
    if not TRANSFER_PROFILE_ENABLED:
        return

    final_payload = {
        "rank": rank,
        "sent_total": profile.sent_total,
        "applied_total": profile.applied_total,
        "acked_total": profile.acked_total,
        "pending_peak": max(profile.pending_peak, pending_count),
    }
    gathered = comm.gather(final_payload, root=0)
    if rank == 0:
        logger.info(
            "TRANSFER_PROFILE runtime=reference_legacy totals=%s",
            {
                "sent_total": sum(item["sent_total"] for item in gathered),
                "applied_total": sum(item["applied_total"] for item in gathered),
                "acked_total": sum(item["acked_total"] for item in gathered),
                "max_pending_peak": max(item["pending_peak"] for item in gathered),
                "per_rank": gathered,
            },
        )


def route_segments_match(vehicle_trans_counts, vehicle_id, vehicle_route_segments, route_index):
    if vehicle_trans_counts[vehicle_id] == 0:
        return route_index == len(vehicle_route_segments) - 1
    return route_index == len(vehicle_route_segments)


def packBigData_add(rank, vehicle_id, current_edge, packBigData, pos_x, pos_y, speed, lane_index, steps):
    vehicle_data_entry = [
        steps,
        rank,
        vehicle_id,
        pos_x,
        pos_y,
        speed,
        current_edge,
        lane_index,
    ]
    packBigData.append(vehicle_data_entry)


def _drain_completed_requests(send_requests):
    active_requests = []
    for request, payload in send_requests:
        if not request.Test():
            active_requests.append((request, payload))
    return active_requests


def _wait_for_send_requests(send_requests: list) -> list:
    if not send_requests:
        return []
    MPI.Request.Waitall([request for request, _ in send_requests])
    return []


def _drain_completed_legacy_send_requests(
    pending_sends: list[LegacyPendingSend],
) -> list[LegacyPendingSend]:
    active_pending_sends: list[LegacyPendingSend] = []
    for pending_send in pending_sends:
        if not pending_send.request.Test():
            active_pending_sends.append(pending_send)
    return active_pending_sends


def _raise_if_legacy_send_requests_timed_out(
    pending_sends: list[LegacyPendingSend],
    current_step: float,
) -> None:
    for pending_send in pending_sends:
        if (current_step - pending_send.started_step) > LEGACY_SEND_TIMEOUT_STEPS:
            raise RuntimeError(
                "Timed out waiting for legacy transfer send completion: "
                f"transfer_id={pending_send.transfer_id} "
                f"vehicle_id={pending_send.vehicle_id} "
                f"to_rank={pending_send.to_rank} "
                f"step={current_step}"
            )


def _wait_for_legacy_send_requests(
    pending_sends: list[LegacyPendingSend],
) -> list[LegacyPendingSend]:
    if not pending_sends:
        return []
    MPI.Request.Waitall([pending_send.request for pending_send in pending_sends])
    return []


def _serialize_message(payload: dict[str, object]) -> str:
    return json.dumps(payload, separators=(",", ":"))


def _deserialize_message(payload: object) -> dict[str, object]:
    if isinstance(payload, str):
        return json.loads(payload)
    return payload


def _ensure_route_cached(
    route_segment: list[str],
    route_cache: dict[tuple[str, ...], str],
    traci_module,
) -> str:
    route_key = tuple(route_segment)
    cached_route_id = route_cache.get(route_key)
    if cached_route_id is not None:
        return cached_route_id

    route_id = f"segment_route_{len(route_cache)}"
    traci_module.route.add(route_id, route_segment)
    route_cache[route_key] = route_id
    return route_id


def _ready_for_segment_transfer(
    snapshot: VehicleSnapshot,
    vehicle_route_segment: list[str],
    lookahead_seconds: float = 2.0,
) -> bool:
    if not vehicle_route_segment:
        return False
    if snapshot.current_edge != vehicle_route_segment[-1]:
        return False
    if snapshot.route_index != len(vehicle_route_segment) - 1:
        return False

    lane_length = traci.lane.getLength(snapshot.lane_id)
    transfer_window = max(snapshot.speed * lookahead_seconds, 1.0)
    return (lane_length - snapshot.lane_position) <= transfer_window


def _all_ranks_finished(comm, local_remaining: int, loop_index: int) -> bool:
    if loop_index % GLOBAL_TERMINATION_CHECK_INTERVAL == 0:
        return comm.allreduce(local_remaining, op=MPI.SUM) == 0
    # Every tick still has a rendezvous so transfers cannot cross simulation times.
    comm.Barrier()
    return False


def _stage_sequence() -> list[str]:
    return [
        "step",
        "collect",
        "plan_transfers",
        "apply_inbound",
        "finalize_outbound",
        "emit_rows",
    ]


def _should_trace_step(step: float) -> bool:
    if not TRACE_ENABLED:
        return False
    if TRACE_WATCH_START >= 0 and TRACE_WATCH_END >= 0:
        return TRACE_WATCH_START <= step <= TRACE_WATCH_END
    return step <= 5.5


def _should_trace_vehicle(vehicle_id: str) -> bool:
    return bool(TRACE_VEHICLE_ID) and vehicle_id == TRACE_VEHICLE_ID


def _partition_owned_vehicle_ids(vehicle_ids: list[str], ledger: TransferLedger) -> list[str]:
    return [vehicle_id for vehicle_id in vehicle_ids if vehicle_id not in ledger.outbound_pending]


def _vehicles_ready_for_output(vehicle_ids: list[str], ledger: TransferLedger) -> list[str]:
    return _partition_owned_vehicle_ids(vehicle_ids, ledger)


def _flush_rows(row_buffer, row_sink):
    if not row_buffer:
        return
    if row_sink is not None:
        row_sink(row_buffer)
    row_buffer.clear()


def _should_emit_vehicle_row(ledger: TransferLedger, vehicle_id: str) -> bool:
    return not should_skip_vehicle_output(ledger, vehicle_id)


def _should_finalize_pending_ack(ledger: TransferLedger, transfer_id: str) -> bool:
    return any(
        pending.transfer_id == transfer_id
        for pending in ledger.outbound_pending.values()
    )


def _handle_incoming_transfer(
    ledger: TransferLedger,
    incoming_payload: dict[str, object],
    vehicle_route_info: dict[str, list[list[str]]],
    edges_of_partitons: dict[str, int],
    traci_module,
    route_cache: dict[tuple[str, ...], str],
) -> Optional[dict[str, str]]:
    incoming = _parse_incoming_transfer(incoming_payload)
    if transfer_already_applied(ledger, incoming.transfer_id):
        return {"kind": "ack", "transfer_id": incoming.transfer_id}
    validate_incoming_transfer(incoming, vehicle_route_info, edges_of_partitons)
    _materialize_incoming_transfer(ledger, incoming, traci_module, route_cache)
    return None


def _parse_incoming_transfer(incoming_payload: dict[str, object]) -> IncomingTransfer:
    return IncomingTransfer(
        transfer_id=str(incoming_payload["transfer_id"]),
        vehicle_id=str(incoming_payload["vehicle_id"]),
        from_rank=int(incoming_payload["from_rank"]),
        to_rank=int(incoming_payload["to_rank"]),
        transfer_count=int(incoming_payload["transfer_count"]),
        lane_id=str(incoming_payload["lane_id"]),
        lane_position=float(incoming_payload["lane_position"]),
        speed=float(incoming_payload["speed"]),
        route_segment=list(incoming_payload["route_segment"]),
    )


def _materialize_incoming_transfer(
    ledger: TransferLedger,
    incoming: IncomingTransfer,
    traci_module,
    route_cache: dict[tuple[str, ...], str],
    **options,
) -> bool:
    if transfer_already_applied(ledger, incoming.transfer_id) or transfer_awaiting_insertion(ledger, incoming):
        return False

    if _should_trace_vehicle(incoming.vehicle_id):
        logger.info(
            "TRACE before_materialize_incoming_transfer transfer_id=%s vehicle=%s",
            incoming.transfer_id,
            incoming.vehicle_id,
        )
    route_id = _ensure_route_cached(incoming.route_segment, route_cache, traci_module)
    traci_module.vehicle.add(
        incoming.vehicle_id,
        routeID=route_id,
        depart="now",
        departPos=0.0,
        departLane="allowed",
        departSpeed=TRANSFER_DEPART_SPEED,
        **options,
    )
    ledger.awaiting_insertion[incoming.vehicle_id] = incoming
    if _should_trace_vehicle(incoming.vehicle_id):
        logger.info(
            "TRACE after_materialize_incoming_transfer transfer_id=%s vehicle=%s",
            incoming.transfer_id,
            incoming.vehicle_id,
        )
    return True


def _boundary_stop_scheduler(vehicle_route_info, edge_owners, rank, ledger):
    lane_cache: dict[tuple[str, str, str], list[tuple[int, float]]] = {}
    waiting = ledger.deferred_stops

    def schedule(vehicle_id: str, segment_index: int, *, after_departure=False) -> None:
        segments = vehicle_route_info[vehicle_id]
        if segment_index + 1 >= len(segments):
            return
        segment = segments[segment_index]
        last_edge = segment[-1]
        next_edge = segments[segment_index + 1][0]
        if edge_owners[next_edge] == rank:
            return
        vehicle_class = traci.vehicle.getVehicleClass(vehicle_id)
        key = (last_edge, next_edge, vehicle_class)
        if key not in lane_cache:
            allowed_lanes = []
            continuing_lanes = []
            for lane_index in range(traci.edge.getLaneNumber(last_edge)):
                lane_id = f"{last_edge}_{lane_index}"
                allowed = traci.lane.getAllowed(lane_id)
                if (allowed and vehicle_class not in allowed) or vehicle_class in traci.lane.getDisallowed(lane_id):
                    continue
                lane = (lane_index, max(0.01, traci.lane.getLength(lane_id) - 0.1))
                allowed_lanes.append(lane)
                if any(link[0].rsplit("_", 1)[0] == next_edge for link in traci.lane.getLinks(lane_id)):
                    continuing_lanes.append(lane)
            lane_cache[key] = continuing_lanes or allowed_lanes
        lanes = lane_cache[key]
        if not lanes:
            raise RuntimeError(f"No usable boundary lane on {last_edge} for {vehicle_id}")
        lane_index, position = lanes[crc32(vehicle_id.encode("utf-8")) % len(lanes)]
        ledger.boundary_lanes[vehicle_id] = f"{last_edge}_{lane_index}"
        earlier_index = next(
            (index for index in range(len(segment) - 2, -1, -1) if segment[index] == last_edge),
            -1,
        )
        if earlier_index >= ledger.segment_route_offsets.get(vehicle_id, 0) or after_departure:
            waiting[vehicle_id] = (earlier_index, last_edge, lane_index, position)
            return
        # SUMO brakes for the stop and leaves the vehicle on the road until the ACK removes it.
        traci.vehicle.setStop(vehicle_id, last_edge, pos=position, laneIndex=lane_index, duration=1_000_000)

    def arm(snapshots, arrived) -> None:
        if not waiting:
            return
        for vehicle_id in arrived:
            waiting.pop(vehicle_id, None)
        for snapshot in snapshots:
            vehicle_id = snapshot.vehicle_id
            stop = waiting.get(vehicle_id)
            if stop is None:
                continue
            earlier_index, edge, lane_index, position = stop
            if snapshot.route_index <= earlier_index:
                continue
            del waiting[vehicle_id]
            distance = traci.vehicle.getDrivingDistance(vehicle_id, edge, position)
            speed = snapshot.speed
            braking_distance = speed * (traci.simulation.getDeltaT() + speed / (2 * traci.vehicle.getDecel(vehicle_id)))
            if distance > braking_distance:
                traci.vehicle.setStop(vehicle_id, edge, pos=position, laneIndex=lane_index, duration=1_000_000)

    return schedule, arm


def _drain_acknowledged_transfers(
    ledger: TransferLedger,
    acked_transfer_ids: list[str],
) -> list[PendingTransfer]:
    completed: list[PendingTransfer] = []
    for transfer_id in acked_transfer_ids:
        if any(pending.transfer_id == transfer_id for pending in ledger.outbound_pending.values()):
            completed.append(finalize_outbound_transfer(ledger, transfer_id))
    return completed


def get_vehicle_attributes(vid):
    # libsumo can read the active vehicle directly without evaluating subscriptions on every step.
    vehicle = traci.vehicle
    pos_x, pos_y = vehicle.getPosition(vid)
    speed = vehicle.getSpeed(vid)
    lane_id = vehicle.getLaneID(vid)
    lane_position = vehicle.getLanePosition(vid)
    route_index = vehicle.getRouteIndex(vid)
    lane_index = lane_id.rsplit("_", 1)[-1]
    current_edge = vehicle.getRoadID(vid)
    return current_edge, pos_x, pos_y, speed, lane_index, lane_id, lane_position, route_index


def _check_source_holds(
    ledger: TransferLedger,
    active_vehicle_ids: list[str],
    step: float,
) -> None:
    if not ledger.source_holds:
        return
    active = active_vehicle_ids if isinstance(active_vehicle_ids, set) else set(active_vehicle_ids)
    for vehicle_id in ledger.source_holds:
        if vehicle_id not in active:
            raise RuntimeError(f"Source vehicle {vehicle_id} left its boundary lane before insertion ACK at {step}")


def _refresh_active_vehicle_ids(active: set[str]) -> None:
    sim = traci.simulation
    if (sim.getStartingTeleportIDList() or sim.getEndingTeleportIDList()
            or sim.getCollidingVehiclesIDList()):
        # Teleport and collision removal ordering can span a step or source cleanup.
        active.clear()
        active.update(traci.vehicle.getIDList())
    else:
        active.update(sim.getDepartedIDList())
        active.difference_update(sim.getArrivedIDList())


def _consume_rebalance_arrivals(ledger, arrived):
    if not ledger.rebalance_arrivals:
        return arrived
    combined = tuple(dict.fromkeys((*arrived, *ledger.rebalance_arrivals)))
    ledger.rebalance_arrivals.clear()
    return combined


def _collect_vehicle_snapshots(
    vehicle_ids: Union[list[str], set[str]], *, ledger: Optional[TransferLedger] = None, route_offsets=None,
    blocked_source_lanes=None,
) -> list[VehicleSnapshot]:
    if route_offsets is None and ledger is not None:
        route_offsets = ledger.segment_route_offsets
    lane_heads = None
    unordered = isinstance(vehicle_ids, set)
    if ledger is not None:
        boundary_lanes = {ledger.boundary_lanes[vid] for vid in vehicle_ids if vid in ledger.boundary_lanes}
        if len(boundary_lanes) * 4 < len(vehicle_ids):
            # A held source or a through vehicle ahead blocks the entire lane.
            # Query each boundary lane once rather than every interior vehicle.
            blocked = ({pending.lane_id for pending in ledger.outbound_pending.values()}
                       if blocked_source_lanes is None else blocked_source_lanes)
            active = vehicle_ids if unordered else set(vehicle_ids)
            lane_heads = {}
            for lane_id in boundary_lanes.difference(blocked):
                positions = [(traci.vehicle.getLanePosition(vid), vid)
                             for vid in traci.lane.getLastStepVehicleIDs(lane_id) if vid in active]
                if not positions:
                    continue
                position, vid = max(positions)
                if ledger.boundary_lanes.get(vid) == lane_id:
                    lane_heads[vid] = (lane_id, position)
            if unordered:
                # Interior vehicles cannot transfer. Retain deferred guards
                # even when their vehicles have not reached a boundary lane.
                vehicle_ids = lane_heads.keys() | active.intersection(ledger.deferred_stops)
    snapshots: list[VehicleSnapshot] = []
    for vehicle_id in vehicle_ids:
        if ledger is not None and vehicle_id not in ledger.deferred_stops:
            expected_lane = ledger.boundary_lanes.get(vehicle_id)
            if expected_lane is None:
                continue
            if lane_heads is None:
                lane_id = traci.vehicle.getLaneID(vehicle_id)
                if lane_id != expected_lane:
                    continue
                lane_position = traci.vehicle.getLanePosition(vehicle_id)
            else:
                head = lane_heads.get(vehicle_id)
                if head is None:
                    continue
                lane_id, lane_position = head
            current_edge, lane_index = lane_id.rsplit("_", 1)
            pos_x = pos_y = 0.0
            speed = traci.vehicle.getSpeed(vehicle_id)
            route_index = traci.vehicle.getRouteIndex(vehicle_id)
        else:
            current_edge, pos_x, pos_y, speed, lane_index, lane_id, lane_position, route_index = (
                get_vehicle_attributes(vehicle_id)
            )
        if route_offsets:
            route_index += route_offsets.get(vehicle_id, 0)
        snapshots.append(
            VehicleSnapshot(
                vehicle_id=vehicle_id,
                current_edge=current_edge,
                pos_x=pos_x,
                pos_y=pos_y,
                speed=speed,
                lane_index=lane_index,
                lane_id=lane_id,
                lane_position=lane_position,
                route_index=route_index,
            )
        )
    if unordered:
        # Preserve the previous sorted source order, sorting only actual hits.
        snapshots.sort(key=lambda snap: snap.vehicle_id)
    return snapshots


def _plan_outbound_transfers(
    snapshots: list[VehicleSnapshot],
    vehicle_route_info: dict[str, list[list[str]]],
    vehicle_trans_counts: dict[str, int],
    edges_of_partitons: dict[str, int],
    rank: int,
    ledger: TransferLedger,
    step: float,
    arrived: tuple[str, ...],
    last_snapshots: dict[str, VehicleSnapshot],
) -> tuple[dict[str, tuple[int, float, float, str, str]], list[dict[str, object]]]:
    vehicle_current_route_index: dict[str, tuple[int, float, float, str, str]] = {}
    outbound_payloads: list[dict[str, object]] = []
    blocked_lanes = {pending.lane_id for pending in ledger.outbound_pending.values() if pending.lane_id}
    candidates: dict[str, tuple[VehicleSnapshot, int]] = {}
    for snapshot in snapshots:
        vehicle_id = snapshot.vehicle_id
        transfer_count = vehicle_trans_counts.get(vehicle_id, 0)
        if vehicle_id not in vehicle_route_info or transfer_count >= len(vehicle_route_info[vehicle_id]):
            logger.warning("Vehicle %s has inconsistent route state and will be skipped", vehicle_id)
            continue

        vehicle_route_segments = vehicle_route_info[vehicle_id][transfer_count]
        if _ready_for_segment_transfer(snapshot, vehicle_route_segments, ledger.handoff_lookahead_seconds):
            next_index = transfer_count + 1
            if next_index == len(vehicle_route_info[vehicle_id]):
                continue

            next_edge = vehicle_route_info[vehicle_id][next_index][0]
            # A rebalanced vehicle can already be on the next segment's rank.
            # Let SUMO remove its old copy before reinserting it on that rank.
            if edges_of_partitons[next_edge] != rank:
                if snapshot.lane_id not in blocked_lanes and ledger.boundary_lanes.get(vehicle_id) == snapshot.lane_id:
                    leader = candidates.get(snapshot.lane_id)
                    if leader is None or snapshot.lane_position > leader[0].lane_position:
                        candidates[snapshot.lane_id] = (snapshot, next_index)
                continue

        vehicle_current_route_index[vehicle_id] = (
            snapshot.route_index,
            snapshot.lane_position,
            snapshot.speed,
            snapshot.lane_id,
            snapshot.current_edge,
        )
    for snapshot, next_index in candidates.values():
        vehicle_id = snapshot.vehicle_id
        # Keep a physical stopping point while SUMO attempts the downstream insertion.
        # The foremost vehicle can transfer while moving if the target admits it promptly.
        if not traci.vehicle.getStops(vehicle_id, 1):
            continue
        leader = traci.vehicle.getLeader(vehicle_id, traci.lane.getLength(snapshot.lane_id) - snapshot.lane_position)
        if leader and leader[0]:
            continue
        pending, payload = _build_segment_transfer(
            vehicle_id, next_index, vehicle_route_info, edges_of_partitons,
            rank, step, snapshot,
        )
        register_outbound_transfer(ledger, pending)
        outbound_payloads.append(payload)
        ledger.source_holds.add(snapshot.vehicle_id)
        ledger.boundary_lanes.pop(snapshot.vehicle_id, None)
        blocked_lanes.add(snapshot.lane_id)

    for vehicle_id in arrived:
        snapshot = last_snapshots.get(vehicle_id)
        next_index = vehicle_trans_counts.get(vehicle_id, 0) + 1
        boundary_lane = ledger.boundary_lanes.pop(vehicle_id, None)
        if vehicle_id in ledger.outbound_pending or next_index >= len(vehicle_route_info.get(vehicle_id, ())):
            continue
        # SUMO can teleport a follower beyond its local route. Keep it behind the held leader.
        if snapshot and snapshot.current_edge != vehicle_route_info[vehicle_id][next_index - 1][-1]:
            snapshot = None
        ledger.deferred_outbound.setdefault(
            vehicle_id,
            _build_segment_transfer(
                vehicle_id, next_index, vehicle_route_info, edges_of_partitons, rank, step, snapshot,
                boundary_lane=boundary_lane,
            ),
        )
    for vehicle_id, (pending, payload) in list(ledger.deferred_outbound.items()):
        if pending.lane_id and pending.lane_id in blocked_lanes:
            continue
        register_outbound_transfer(ledger, pending)
        outbound_payloads.append(payload)
        blocked_lanes.add(pending.lane_id)
        del ledger.deferred_outbound[vehicle_id]
    return vehicle_current_route_index, outbound_payloads


def _build_segment_transfer(
    vehicle_id, next_index, vehicle_route_info, edge_owners, rank, step, snapshot,
    *, boundary_lane=None,
) -> tuple[PendingTransfer, dict[str, object]]:
    segment = vehicle_route_info[vehicle_id][next_index]
    return build_outbound_message(
        vehicle_id=vehicle_id,
        from_rank=rank,
        to_rank=edge_owners[segment[0]],
        transfer_count=next_index,
        lane_id=snapshot.lane_id if snapshot else boundary_lane or "",
        lane_position=snapshot.lane_position if snapshot else 0.0,
        speed=snapshot.speed if snapshot else 0.0,
        route_segment=segment,
        step=step,
    )


def _send_outbound_messages(
    outbound_payloads: list[dict[str, object]],
    transfer_comm,
    send_requests: list,
) -> list:
    for payload in outbound_payloads:
        serialized = _serialize_message(payload)
        send_requests.append(
            (transfer_comm.isend(serialized, dest=int(payload["to_rank"]), tag=TRANSFER_TAG), serialized)
        )
    return send_requests


def _send_insertion_ack(incoming: IncomingTransfer, transfer_comm, send_requests: list) -> None:
    payload = _serialize_message({"kind": "ack", "transfer_id": incoming.transfer_id})
    send_requests.append((transfer_comm.isend(payload, dest=incoming.from_rank, tag=TRANSFER_TAG), payload))


def _acknowledge_insertions(
    ledger: TransferLedger,
    vehicle_trans_counts: dict[str, int],
    transfer_comm,
    send_requests: list,
) -> tuple[int, int]:
    inserted = confirm_incoming_insertions(ledger, traci)
    local_acks = 0
    for incoming in inserted:
        vehicle_trans_counts[incoming.vehicle_id] = incoming.transfer_count
        if incoming.from_rank == incoming.to_rank:
            finalize_outbound_transfer(ledger, incoming.transfer_id)
            local_acks += 1
        else:
            _send_insertion_ack(incoming, transfer_comm, send_requests)
    return len(inserted), local_acks


def _transfer_neighbors(vehicle_route_info, edge_owners, rank) -> list[int]:
    neighbors = set()
    for segments in vehicle_route_info.values():
        owners = [edge_owners[segment[0]] for segment in segments]
        for source, target in zip(owners, owners[1:]):
            if source == rank and target != rank:
                neighbors.add(target)
            if target == rank and source != rank:
                neighbors.add(source)
    return sorted(neighbors)


def _exchange_neighbor_batches(transfer_comm, neighbors, outgoing, tick, tag) -> list:
    unknown = set(outgoing).difference(neighbors)
    if unknown:
        raise RuntimeError(f"Transfer destinations outside the neighbor graph: {sorted(unknown)}")
    requests = [
        transfer_comm.isend((tick, outgoing.get(peer, [])), dest=peer, tag=tag)
        for peer in neighbors
    ]
    incoming = []
    for peer in neighbors:
        received_tick, messages = transfer_comm.recv(source=peer, tag=tag)
        if received_tick != tick:
            raise RuntimeError(f"Neighbor {peer} sent tick {received_tick}, expected tick {tick}")
        incoming.extend(messages)
    if requests:
        MPI.Request.Waitall(requests)
    return incoming


def _apply_inbound_messages(
    transfer_comm,
    ledger: TransferLedger,
    vehicle_route_info: dict[str, list[list[str]]],
    edges_of_partitons: dict[str, int],
    rank: int,
    send_requests: list,
    staged_inbound_transfers: dict[str, IncomingTransfer],
    step: float,
) -> tuple[list[str], list]:
    acked_transfer_ids: list[str] = []
    while transfer_comm.Iprobe(source=MPI.ANY_SOURCE, tag=TRANSFER_TAG):
        incoming_payload = _deserialize_message(
            transfer_comm.recv(source=MPI.ANY_SOURCE, tag=TRANSFER_TAG)
        )
        if incoming_payload["kind"] == "transfer":
            if _should_trace_step(step):
                logger.info(
                    "TRACE recv transfer transfer_id=%s vehicle=%s from=%s to=%s step=%.1f",
                    incoming_payload["transfer_id"],
                    incoming_payload["vehicle_id"],
                    incoming_payload["from_rank"],
                    incoming_payload["to_rank"],
                    step,
                )
                logger.info(
                    "TRACE before_stage_transfer transfer_id=%s vehicle=%s step=%.1f",
                    incoming_payload["transfer_id"],
                    incoming_payload["vehicle_id"],
                    step,
                )
            incoming = _parse_incoming_transfer(incoming_payload)
            if transfer_already_applied(ledger, incoming.transfer_id):
                if incoming.from_rank != rank:
                    _send_insertion_ack(incoming, transfer_comm, send_requests)
                continue
            if incoming.to_rank != rank:
                raise ValueError(f"Transfer {incoming.transfer_id} was sent to the wrong rank {rank}")
            if transfer_awaiting_insertion(ledger, incoming):
                continue
            validate_incoming_transfer(incoming, vehicle_route_info, edges_of_partitons)
            staged_inbound_transfers.setdefault(incoming.transfer_id, incoming)
            if _should_trace_step(step):
                logger.info(
                    "TRACE after_stage_transfer transfer_id=%s vehicle=%s step=%.1f",
                    incoming.transfer_id,
                    incoming.vehicle_id,
                    step,
                )
            continue

        if incoming_payload["kind"] == "ack" and _should_finalize_pending_ack(
            ledger,
            str(incoming_payload["transfer_id"]),
        ):
            if _should_trace_step(step):
                logger.info(
                    "TRACE recv ack transfer_id=%s step=%.1f",
                    incoming_payload["transfer_id"],
                    step,
                )
            acked_transfer_ids.append(str(incoming_payload["transfer_id"]))
    return acked_transfer_ids, send_requests


def _materialize_staged_inbound_transfers(
    staged_inbound_transfers: dict[str, IncomingTransfer],
    ledger: TransferLedger,
    route_cache: dict[tuple[str, ...], str],
    vehicle_route_info,
    vehicle_options,
    boundary_stop,
) -> None:
    for transfer_id, incoming in list(staged_inbound_transfers.items()):
        prior = ledger.outbound_pending.get(incoming.vehicle_id)
        if prior is not None and prior.transfer_id != transfer_id:
            continue
        queued = _materialize_incoming_transfer(
            ledger, incoming, traci, route_cache,
            **segment_vehicle_options(
                vehicle_options.get(incoming.vehicle_id, {}),
                last=incoming.transfer_count == len(vehicle_route_info[incoming.vehicle_id]) - 1,
            ),
        )
        if queued:
            boundary_stop(incoming.vehicle_id, incoming.transfer_count)
        del staged_inbound_transfers[transfer_id]


def _finalize_completed_transfers(
    completed: list[PendingTransfer],
    step: float,
    arrived: tuple[str, ...],
    *, active_vehicle_ids: Optional[set[str]] = None,
) -> tuple[str, ...]:
    if not completed:
        return ()
    if active_vehicle_ids is None:
        active_vehicle_ids = set(traci.vehicle.getIDList())
    removed = set()
    for pending in completed:
        if _should_trace_step(step):
            logger.info(
                "TRACE finalize ack transfer_id=%s vehicle=%s",
                pending.transfer_id,
                pending.vehicle_id,
            )
        if pending.vehicle_id in active_vehicle_ids:
            traci.vehicle.remove(vehID=pending.vehicle_id)
            removed.add(pending.vehicle_id)
    active_vehicle_ids.difference_update(removed)
    if not removed:
        return ()
    # Removing a source copy also flushes unrelated SUMO removals, including
    # vehicles that teleported beyond the end of a segment during the last step.
    already_seen = removed.union(arrived)
    late = tuple(vid for vid in traci.simulation.getArrivedIDList() if vid not in already_seen)
    active_vehicle_ids.difference_update(late)
    return late


def _emit_output_rows(
    snapshots: list[VehicleSnapshot],
    ledger: TransferLedger,
    row_buffer: list,
    row_sink,
    rank: int,
    step: float,
) -> int:
    if row_sink is None:
        return sum(snapshot.vehicle_id not in ledger.outbound_pending for snapshot in snapshots)
    emitted = 0
    ready_vehicle_ids = set(_vehicles_ready_for_output(
        [snapshot.vehicle_id for snapshot in snapshots],
        ledger,
    ))
    for snapshot in snapshots:
        if snapshot.vehicle_id not in ready_vehicle_ids:
            continue
        packBigData_add(
            rank,
            snapshot.vehicle_id,
            snapshot.current_edge,
            row_buffer,
            snapshot.pos_x,
            snapshot.pos_y,
            snapshot.speed,
            snapshot.lane_index,
            step,
        )
        emitted += 1
        if len(row_buffer) >= ROW_FLUSH_INTERVAL:
            _flush_rows(row_buffer, row_sink)
    return emitted


def _update_vehicle_data_reference_legacy(
    recv_payload: dict[str, object],
    vehicle_route_info: dict[str, list[list[str]]],
    route_cache: dict[tuple[str, ...], str],
    traci_module,
    **options,
) -> None:
    vehicle_id = str(recv_payload["vehicle_id"])
    transfer_count = int(recv_payload["transfer_count"])

    vehicle_route_segment = vehicle_route_info[vehicle_id][transfer_count]
    route_id = _ensure_route_cached(vehicle_route_segment, route_cache, traci_module)
    traci_module.vehicle.add(
        vehicle_id,
        routeID=route_id,
        depart="now",
        departPos=0.0,
        departLane="allowed",
        departSpeed=TRANSFER_DEPART_SPEED,
        **options,
    )


def _build_reference_legacy_transfer_payload(
    vehicle_id: str,
    from_rank: int,
    to_rank: int,
    speed: float,
    lane_position: float,
    lane_id: str,
    transfer_count: int,
) -> dict[str, object]:
    return {
        "kind": "transfer",
        "transfer_id": build_transfer_id(vehicle_id, transfer_count, from_rank, to_rank),
        "vehicle_id": vehicle_id,
        "from_rank": from_rank,
        "to_rank": to_rank,
        "speed": speed,
        "lane_position": lane_position,
        "lane_id": lane_id,
        "transfer_count": transfer_count,
    }


def _validate_reference_legacy_transfer_payload(
    recv_payload: dict[str, object],
    vehicle_route_info: dict[str, list[list[str]]],
    edges_of_partitons: dict[str, int],
    rank: int,
) -> None:
    vehicle_id = str(recv_payload["vehicle_id"])
    if vehicle_id not in vehicle_route_info:
        raise ValueError(f"Unknown vehicle in legacy transfer: {vehicle_id}")

    transfer_count = int(recv_payload["transfer_count"])
    if transfer_count <= 0:
        raise ValueError("legacy transfer_count must reference the next route segment")
    if transfer_count >= len(vehicle_route_info[vehicle_id]):
        raise ValueError("legacy transfer_count exceeds available route segments")

    route_segment = vehicle_route_info[vehicle_id][transfer_count]
    if not route_segment:
        raise ValueError("legacy transfer route segment is empty")

    expected_rank = edges_of_partitons.get(route_segment[0])
    if expected_rank != rank:
        raise ValueError(
            f"legacy transfer targets wrong partition: expected {expected_rank}, got {rank}"
        )
    if int(recv_payload.get("to_rank", rank)) != rank:
        raise ValueError("legacy transfer payload to_rank does not match receiver rank")
    if float(recv_payload["lane_position"]) < 0:
        raise ValueError("legacy transfer lane_position must be non-negative")


def _apply_reference_legacy_incoming_transfer(
    recv_payload: dict[str, object],
    vehicle_route_info: dict[str, list[list[str]]],
    edges_of_partitons: dict[str, int],
    rank: int,
    ledger: TransferLedger,
    route_cache: dict[tuple[str, ...], str],
    vehicle_options=None,
) -> bool:
    transfer_id = str(recv_payload.get("transfer_id", ""))
    if transfer_id and transfer_already_applied(ledger, transfer_id):
        return False

    _validate_reference_legacy_transfer_payload(
        recv_payload,
        vehicle_route_info,
        edges_of_partitons,
        rank,
    )
    vehicle_id = str(recv_payload["vehicle_id"])
    transfer_count = int(recv_payload["transfer_count"])
    incoming = _parse_incoming_transfer(
        {**recv_payload, "route_segment": vehicle_route_info[vehicle_id][transfer_count]}
    )
    return _materialize_incoming_transfer(
        ledger, incoming, traci, route_cache,
        **segment_vehicle_options(
            (vehicle_options or {}).get(vehicle_id, {}),
            last=transfer_count == len(vehicle_route_info[vehicle_id]) - 1,
        ),
    )


def _run_reference_legacy_simulation(
    partition_route_sets,
    vehicle_route_info,
    edges_of_partitons,
    detailed_routes,
    rank,
    comm,
    row_sink,
    vehicle_options,
):
    transfer_comm = comm.Dup()

    legacy_ledger = TransferLedger(handoff_lookahead_seconds=2 * traci.simulation.getDeltaT())
    boundary_stop, arm_boundary_stops = _boundary_stop_scheduler(vehicle_route_info, edges_of_partitons, rank, legacy_ledger)
    init_simulation(
        detailed_routes, edges_of_partitons, rank, partition_route_sets, vehicle_options,
        boundary_stop=boundary_stop,
    )

    row_buffer = []
    row_count = 0
    vehicle_trans_counts = {veh_id: 0 for veh_id in vehicle_route_info.keys()}
    pending_sends: list[LegacyPendingSend] = []
    control_send_requests: list[tuple[object, str]] = []
    last_rebalance_step = None
    staged_inbound_transfers: dict[str, IncomingTransfer] = {}
    last_snapshots: dict[str, VehicleSnapshot] = {}
    late_arrivals: tuple[str, ...] = ()
    route_cache: dict[tuple[str, ...], str] = {}
    loop_index = 0
    phase_profile = _new_phase_profile()
    transfer_profile = _new_transfer_profile(start_step=0.5)

    steps = 0.5
    while True:
        phase_profile.iterations += 1
        phase_started_at = perf_counter()
        legacy_ledger.rebalance_departed.clear()
        traci.simulationStep()
        _profile_add(phase_profile, "step", phase_started_at)

        phase_started_at = perf_counter()
        applied, local_acks = _acknowledge_insertions(
            legacy_ledger, vehicle_trans_counts, transfer_comm, control_send_requests,
        )
        for _ in range(applied):
            _record_transfer_applied(transfer_profile)
        _record_transfer_acked(transfer_profile, local_acks)
        active_vehicle_ids = list(traci.vehicle.getIDList())
        _check_source_holds(legacy_ledger, active_vehicle_ids, steps)
        arrived = _consume_rebalance_arrivals(legacy_ledger, late_arrivals + traci.simulation.getArrivedIDList())
        _profile_add(phase_profile, "freeze_cleanup", phase_started_at)
        owned_vehicle_ids = _partition_owned_vehicle_ids(active_vehicle_ids, legacy_ledger)

        phase_started_at = perf_counter()
        snapshots = _collect_vehicle_snapshots(
            owned_vehicle_ids, ledger=legacy_ledger if row_sink is None and not ENABLE_REBALANCE else None,
            route_offsets=legacy_ledger.segment_route_offsets,
        )
        arm_boundary_stops(snapshots, arrived)
        if row_sink is None:
            row_count += len(owned_vehicle_ids)
        else:
            for snapshot in snapshots:
                packBigData_add(
                    rank, snapshot.vehicle_id, snapshot.current_edge, row_buffer,
                    snapshot.pos_x, snapshot.pos_y, snapshot.speed, snapshot.lane_index, steps,
                )
                row_count += 1
                if len(row_buffer) >= ROW_FLUSH_INTERVAL:
                    _flush_rows(row_buffer, row_sink)

        vehicle_current_route_index, outbound = _plan_outbound_transfers(
            snapshots, vehicle_route_info, vehicle_trans_counts, edges_of_partitons,
            rank, legacy_ledger, steps, arrived, last_snapshots,
        )
        last_snapshots = {snapshot.vehicle_id: snapshot for snapshot in snapshots}
        for payload in outbound:
            pending = legacy_ledger.outbound_pending[str(payload["vehicle_id"])]
            serialized = _serialize_message(payload)
            pending_sends.append(
                LegacyPendingSend(
                    transfer_id=pending.transfer_id,
                    vehicle_id=pending.vehicle_id,
                    to_rank=pending.to_rank,
                    started_step=steps,
                    request=transfer_comm.isend(serialized, dest=pending.to_rank, tag=TRANSFER_TAG),
                    payload=serialized,
                )
            )
            _record_transfer_sent(transfer_profile)
        _profile_add(phase_profile, "vehicle_loop", phase_started_at)

        phase_started_at = perf_counter()
        acked_transfer_ids, control_send_requests = _apply_inbound_messages(
            transfer_comm, legacy_ledger, vehicle_route_info, edges_of_partitons,
            rank, control_send_requests, staged_inbound_transfers, steps,
        )
        _profile_add(phase_profile, "inbound", phase_started_at)

        phase_started_at = perf_counter()
        if pending_sends:
            pending_sends = _drain_completed_legacy_send_requests(pending_sends)
            _raise_if_legacy_send_requests_timed_out(pending_sends, current_step=steps)
        control_send_requests = _drain_completed_requests(control_send_requests)

        completed_transfers = _drain_acknowledged_transfers(legacy_ledger, acked_transfer_ids)
        late_arrivals = _finalize_completed_transfers(completed_transfers, steps, arrived)
        _record_transfer_acked(transfer_profile, len(completed_transfers))
        _materialize_staged_inbound_transfers(
            staged_inbound_transfers, legacy_ledger, route_cache, vehicle_route_info, vehicle_options,
            boundary_stop,
        )
        _update_transfer_pending_peak(transfer_profile, len(legacy_ledger.outbound_pending))
        _profile_add(phase_profile, "pending_finalize", phase_started_at)

        phase_started_at = perf_counter()
        local_remaining = (
            traci.simulation.getMinExpectedNumber()
            + len(legacy_ledger.outbound_pending)
            + len(legacy_ledger.awaiting_insertion)
            + len(legacy_ledger.deferred_outbound)
            + len(staged_inbound_transfers)
            + len(late_arrivals)
        )
        if _all_ranks_finished(comm, local_remaining, loop_index):
            _profile_add(phase_profile, "sync", phase_started_at)
            break
        _profile_add(phase_profile, "sync", phase_started_at)
        _maybe_log_transfer_window(
            rank,
            comm,
            transfer_profile,
            steps,
            len(legacy_ledger.outbound_pending),
        )

        if ENABLE_REBALANCE:
            phase_started_at = perf_counter()
            vehicle_trans_counts, last_rebalance_step = sumo_snapshot_v3(
                steps,
                rank,
                comm,
                partition_route_sets,
                vehicle_current_route_index,
                vehicle_trans_counts,
                legacy_ledger,
                last_rebalance_step,
                vehicle_options,
                edges_of_partitions=edges_of_partitons, boundary_stop=boundary_stop,
                staged_inbound_transfers=staged_inbound_transfers, last_snapshots=last_snapshots,
                active_vehicle_ids=set(active_vehicle_ids),
            )
            _profile_add(phase_profile, "rebalance", phase_started_at)
        steps += 1.0
        loop_index += 1

    _flush_rows(row_buffer, row_sink)
    if pending_sends:
        pending_sends = _wait_for_legacy_send_requests(pending_sends)
    if control_send_requests:
        control_send_requests = _wait_for_send_requests(control_send_requests)
    transfer_comm.Free()
    _log_phase_profile(rank, phase_profile, "reference_legacy")
    _log_transfer_profile(rank, comm, transfer_profile, len(legacy_ledger.outbound_pending))
    logger.info(
        "Rank %s finished reference legacy simulation with %s rows",
        rank,
        row_count,
    )
    return row_count


def _run_staged_ack_simulation(
    partition_route_sets, vehicle_route_info, edges_of_partitons, detailed_routes,
    rank, comm, row_sink, vehicle_options,
):
    transfer_comm = comm.Dup()

    ledger = TransferLedger(handoff_lookahead_seconds=2 * traci.simulation.getDeltaT())
    last_snapshots: dict[str, VehicleSnapshot] = {}
    late_arrivals: tuple[str, ...] = ()
    boundary_stop, arm_boundary_stops = _boundary_stop_scheduler(vehicle_route_info, edges_of_partitons, rank, ledger)
    init_simulation(
        detailed_routes, edges_of_partitons, rank, partition_route_sets, vehicle_options,
        boundary_stop=boundary_stop,
    )

    row_buffer = []
    row_count = 0
    vehicle_trans_counts = {veh_id: 0 for veh_id in vehicle_route_info.keys()}
    send_requests = []
    staged_inbound_transfers: dict[str, IncomingTransfer] = {}
    last_rebalance_step = None
    route_cache: dict[tuple[str, ...], str] = {}
    loop_index = 0

    steps = 0.5
    while True:
        ledger.rebalance_departed.clear()
        _materialize_staged_inbound_transfers(
            staged_inbound_transfers, ledger, route_cache, vehicle_route_info, vehicle_options,
            boundary_stop,
        )
        if _should_trace_step(steps):
            logger.info("TRACE before_simulation_step step=%.1f rank=%s", steps, rank)
        traci.simulationStep()
        _acknowledge_insertions(ledger, vehicle_trans_counts, transfer_comm, send_requests)
        active_vehicle_ids = list(traci.vehicle.getIDList())
        _check_source_holds(ledger, active_vehicle_ids, steps)
        arrived = _consume_rebalance_arrivals(ledger, late_arrivals + traci.simulation.getArrivedIDList())

        if _should_trace_step(steps):
            logger.info(
                "TRACE loop_start step=%.1f rank=%s active=%s pending=%s",
                steps,
                rank,
                len(active_vehicle_ids),
                len(ledger.outbound_pending),
            )

        owned_vehicle_ids = _partition_owned_vehicle_ids(active_vehicle_ids, ledger)
        vehicle_snapshots = _collect_vehicle_snapshots(
            owned_vehicle_ids, ledger=ledger if row_sink is None and not ENABLE_REBALANCE else None,
            route_offsets=ledger.segment_route_offsets,
        )
        arm_boundary_stops(vehicle_snapshots, arrived)
        vehicle_current_route_index, outbound_payloads = _plan_outbound_transfers(
            vehicle_snapshots,
            vehicle_route_info,
            vehicle_trans_counts,
            edges_of_partitons,
            rank,
            ledger,
            steps,
            arrived,
            last_snapshots,
        )
        last_snapshots = {snapshot.vehicle_id: snapshot for snapshot in vehicle_snapshots}
        if _should_trace_step(steps):
            logger.info(
                "TRACE after_plan step=%.1f rank=%s owned=%s outbound=%s",
                steps,
                rank,
                len(owned_vehicle_ids),
                len(outbound_payloads),
            )
        send_requests = _send_outbound_messages(outbound_payloads, transfer_comm, send_requests)
        acked_transfer_ids, send_requests = _apply_inbound_messages(
            transfer_comm,
            ledger,
            vehicle_route_info,
            edges_of_partitons,
            rank,
            send_requests,
            staged_inbound_transfers,
            steps,
        )
        if _should_trace_step(steps):
            logger.info(
                "TRACE after_apply_inbound step=%.1f rank=%s acked=%s pending=%s",
                steps,
                rank,
                len(acked_transfer_ids),
                len(ledger.outbound_pending),
            )
        completed_transfers = _drain_acknowledged_transfers(ledger, acked_transfer_ids)
        late_arrivals = _finalize_completed_transfers(completed_transfers, steps, arrived)
        if row_sink is None:
            row_count += sum(vid not in ledger.outbound_pending for vid in owned_vehicle_ids)
        else:
            row_count += _emit_output_rows(
                vehicle_snapshots,
                ledger,
                row_buffer,
                row_sink,
                rank,
                steps,
            )

        send_requests = _drain_completed_requests(send_requests)

        local_remaining = (
            traci.simulation.getMinExpectedNumber()
            + len(ledger.outbound_pending)
            + len(ledger.awaiting_insertion)
            + len(ledger.deferred_outbound)
            + len(staged_inbound_transfers)
            + len(late_arrivals)
        )
        if _should_trace_step(steps):
            logger.info(
                "TRACE before_allreduce step=%.1f rank=%s local_remaining=%s pending=%s",
                steps,
                rank,
                local_remaining,
                len(ledger.outbound_pending),
            )
        if _all_ranks_finished(comm, local_remaining, loop_index):
            break

        if ENABLE_REBALANCE:
            vehicle_trans_counts, last_rebalance_step = sumo_snapshot_v3(
                steps,
                rank,
                comm,
                partition_route_sets,
                vehicle_current_route_index,
                vehicle_trans_counts,
                ledger,
                last_rebalance_step,
                vehicle_options,
                edges_of_partitions=edges_of_partitons, boundary_stop=boundary_stop,
                staged_inbound_transfers=staged_inbound_transfers, last_snapshots=last_snapshots,
                active_vehicle_ids=set(active_vehicle_ids),
            )
        steps += 1.0
        loop_index += 1

    _flush_rows(row_buffer, row_sink)
    if send_requests:
        send_requests = _wait_for_send_requests(send_requests)
    transfer_comm.Free()
    logger.info("Rank %s finished simulation with %s rows", rank, row_count)
    return row_count


def _run_neighbor_simulation(
    partition_route_sets, vehicle_route_info, edges_of_partitons, detailed_routes,
    rank, comm, row_sink, vehicle_options, *, audit=None,
):
    transfer_comm = comm.Dup()
    terminal_edges = {}
    if audit is not None:
        audit.update(arrivals=[], transfers=0, rebalance_enabled=ENABLE_REBALANCE,
                     departures={}, terminal_times={})
    neighbors = [peer for peer in range(comm.size) if peer != rank] if ENABLE_REBALANCE else _transfer_neighbors(
        vehicle_route_info, edges_of_partitons, rank,
    )
    ledger = TransferLedger(handoff_lookahead_seconds=2 * traci.simulation.getDeltaT())
    boundary_stop, arm_boundary_stops = _boundary_stop_scheduler(
        vehicle_route_info, edges_of_partitons, rank, ledger,
    )
    init_simulation(
        detailed_routes, edges_of_partitons, rank, partition_route_sets, vehicle_options,
        boundary_stop=boundary_stop,
    )
    vehicle_trans_counts = {vid: 0 for vid in vehicle_route_info}
    staged_inbound_transfers: dict[str, IncomingTransfer] = {}
    route_cache: dict[tuple[str, ...], str] = {}
    last_snapshots: dict[str, VehicleSnapshot] = {}
    duplicate_acks = {}
    rows = []
    row_count = 0
    loop_index = 0
    steps = 0.5
    phase_profile = _new_phase_profile()
    transfer_profile = _new_transfer_profile(start_step=steps)
    active = set(traci.vehicle.getIDList())
    last_rebalance_step = None
    rebalance_compute_seconds = 0.0

    if audit is not None:
        comm.barrier()
        core_start = perf_counter()
    while True:
        phase_profile.iterations += 1
        started = perf_counter()
        cpu_started = thread_time() if ENABLE_REBALANCE else 0.0
        ledger.rebalance_departed.clear()
        traci.simulationStep()
        if ENABLE_REBALANCE:
            rebalance_compute_seconds += thread_time() - cpu_started
        _profile_add(phase_profile, "step", started)

        started = perf_counter()
        _refresh_active_vehicle_ids(active)
        inserted = confirm_incoming_insertions(ledger, traci)
        ack_batches = duplicate_acks
        duplicate_acks = {}
        for incoming in inserted:
            vehicle_trans_counts[incoming.vehicle_id] = incoming.transfer_count
            _record_transfer_applied(transfer_profile)
            if incoming.from_rank == rank:
                finalize_outbound_transfer(ledger, incoming.transfer_id)
                _record_transfer_acked(transfer_profile, 1)
            else:
                if audit is not None:
                    audit["transfers"] += 1
                ack_batches.setdefault(incoming.from_rank, []).append(incoming.transfer_id)
        arrived = _consume_rebalance_arrivals(ledger, tuple(traci.simulation.getArrivedIDList()))
        _profile_add(phase_profile, "freeze_cleanup", started)

        # Actual insertion ACKs release the source lanes before another head is selected.
        started = perf_counter()
        ack_ids = _exchange_neighbor_batches(
            transfer_comm, neighbors, ack_batches, loop_index, TRANSFER_TAG + 1,
        )
        _profile_add(phase_profile, "sync", started)
        started = perf_counter()
        completed = _drain_acknowledged_transfers(ledger, ack_ids)
        arrived += _finalize_completed_transfers(completed, steps, arrived, active_vehicle_ids=active)
        _record_transfer_acked(transfer_profile, len(completed))
        _profile_add(phase_profile, "pending_finalize", started)

        # Rebalance after confirmed source copies are gone, before a new head
        # makes the same busy road ineligible with another pending handoff.
        if ENABLE_REBALANCE:
            started = perf_counter()
            checks_before = ledger.rebalance_stats.get("checkpoints", 0)
            vehicle_trans_counts, last_rebalance_step = sumo_snapshot_v3(
                steps, rank, comm, partition_route_sets, {}, vehicle_trans_counts, ledger,
                last_rebalance_step, vehicle_options,
                edges_of_partitions=edges_of_partitons, boundary_stop=boundary_stop,
                staged_inbound_transfers=staged_inbound_transfers, active_vehicle_ids=active,
                last_snapshots=last_snapshots, compute_seconds=rebalance_compute_seconds,
            )
            if ledger.rebalance_stats.get("checkpoints", 0) != checks_before:
                rebalance_compute_seconds = 0.0
            arrived = _consume_rebalance_arrivals(ledger, arrived)
            _profile_add(phase_profile, "rebalance", started)

        started = perf_counter()
        if audit is not None:
            # Keep the native route endpoint while the vehicle is still present.
            # SUMO also reports arrivals at the end of intermediate route segments.
            now = traci.simulation.getTime()
            for vid in set(traci.simulation.getDepartedIDList()) | ledger.rebalance_departed:
                if vid in active:
                    terminal_edges[vid] = traci.vehicle.getRoute(vid)[-1]
                    audit["departures"].setdefault(vid, now)
            for vid in arrived:
                endpoint = terminal_edges.pop(vid, None)
                if vid not in vehicle_route_info or vehicle_trans_counts[vid] == len(vehicle_route_info[vid]) - 1:
                    audit["arrivals"].append((vid, endpoint))
                    audit["terminal_times"][vid] = now
        _check_source_holds(ledger, active, steps)
        owned = _partition_owned_vehicle_ids(sorted(active), ledger)
        snapshots = _collect_vehicle_snapshots(
            owned, ledger=ledger if row_sink is None else None, route_offsets=ledger.segment_route_offsets,
        )
        arm_boundary_stops(snapshots, arrived)
        if row_sink is None:
            row_count += len(owned)
        else:
            row_count += _emit_output_rows(snapshots, ledger, rows, row_sink, rank, steps)
        vehicle_current_route_index, outbound = _plan_outbound_transfers(
            snapshots, vehicle_route_info, vehicle_trans_counts, edges_of_partitons,
            rank, ledger, steps, arrived, last_snapshots,
        )
        last_snapshots = {snapshot.vehicle_id: snapshot for snapshot in snapshots}
        request_batches = {}
        for payload in outbound:
            request_batches.setdefault(int(payload["to_rank"]), []).append(payload)
            _record_transfer_sent(transfer_profile)
        local_requests = request_batches.pop(rank, [])
        _profile_add(phase_profile, "vehicle_loop", started)

        started = perf_counter()
        received = _exchange_neighbor_batches(
            transfer_comm, neighbors, request_batches, loop_index, TRANSFER_TAG,
        )
        _profile_add(phase_profile, "sync", started)
        started = perf_counter()
        for payload in local_requests + received:
            incoming = _parse_incoming_transfer(payload)
            if incoming.to_rank != rank:
                raise ValueError(f"Transfer {incoming.transfer_id} was sent to the wrong rank {rank}")
            if transfer_already_applied(ledger, incoming.transfer_id):
                if incoming.from_rank != rank:
                    duplicate_acks.setdefault(incoming.from_rank, []).append(incoming.transfer_id)
                continue
            if transfer_awaiting_insertion(ledger, incoming):
                continue
            validate_incoming_transfer(incoming, vehicle_route_info, edges_of_partitons)
            staged_inbound_transfers.setdefault(incoming.transfer_id, incoming)
        _profile_add(phase_profile, "inbound", started)

        started = perf_counter()
        _materialize_staged_inbound_transfers(
            staged_inbound_transfers, ledger, route_cache, vehicle_route_info, vehicle_options,
            boundary_stop,
        )
        _update_transfer_pending_peak(transfer_profile, len(ledger.outbound_pending))
        _profile_add(phase_profile, "pending_finalize", started)

        started = perf_counter()
        local_remaining = (
            traci.simulation.getMinExpectedNumber() + len(ledger.outbound_pending)
            + len(ledger.awaiting_insertion) + len(ledger.deferred_outbound)
            + len(staged_inbound_transfers)
        )
        finished = False
        if loop_index % GLOBAL_TERMINATION_CHECK_INTERVAL == 0:
            finished = comm.allreduce(local_remaining, op=MPI.SUM) == 0
        _profile_add(phase_profile, "sync", started)
        if finished:
            break
        _maybe_log_transfer_window(rank, comm, transfer_profile, steps, len(ledger.outbound_pending))
        loop_index += 1
        steps += 1.0

    if audit is not None:
        audit.update(core_seconds=perf_counter() - core_start, steps=loop_index + 1,
                     checkpoints=ledger.rebalance_stats.get("checkpoints", 0),
                     migrated=ledger.rebalance_stats.get("received", 0))
    _flush_rows(rows, row_sink)
    transfer_comm.Free()
    _log_phase_profile(rank, phase_profile, "neighbor_sync")
    _log_transfer_profile(rank, comm, transfer_profile, len(ledger.outbound_pending))
    return row_count


def _observe_region_tick(snapshots, routes, counts, owners, rank, ledger, step, arrived, last):
    """Observation hook for full-route regional execution; does not plan traffic."""


def _observe_region_migration(outcome, context):
    """Observation hook for replayable ownership transactions."""


def _run_persistent_regions(*args):
    from . import regional_runtime
    import sys
    return regional_runtime.run(sys.modules[__name__], *args)


def run_simulation(
    partition_route_sets, vehicle_route_info, edges_of_partitons, sumo_cfg_file,
    detailed_routes, rank, comm, row_sink=None, *, vehicle_options=None, vehicle_types=(), audit=None,
):
    runtime = _run_reference_legacy_simulation
    if RUNTIME_MODE == "staged_ack":
        runtime = _run_staged_ack_simulation
    elif RUNTIME_MODE == "neighbor_sync":
        runtime = _run_neighbor_simulation
    elif RUNTIME_MODE == "persistent_regions":
        runtime = _run_persistent_regions
    if audit is not None and RUNTIME_MODE != "neighbor_sync":
        raise ValueError("Terminal audit requires neighbor_sync")
    sumo_binary = os.environ.get("PARALLEL_SUMO_SUMO_BINARY", "sumo")
    command = [sumo_binary, "-c", sumo_cfg_file, "--no-warnings"]
    if RUNTIME_MODE == "persistent_regions":
        # Generic LC state getters use SUMO's output precision. Two decimal
        # places discard history before migration even starts.
        command.extend(["--precision", "12"])
        # Position-zero and recovered free-position handoffs share native lanes.
        # A failed zero-position attempt must not suppress a later safe gap
        # search on that lane. Eager insertion retains every native safety check.
        command.extend(["--eager-insert", "true"])
    with TemporaryDirectory(prefix="parallel-sumo-") as temp_dir:
        if vehicle_types:
            # Load only the type definitions. The workers still insert the vehicles themselves.
            type_file = Path(temp_dir) / "vehicle-types.add.xml"
            root = ET.Element("additional")
            root.extend(vehicle_types)
            ET.ElementTree(root).write(type_file, encoding="utf-8", xml_declaration=True)
            command.extend(["--additional-files", str(type_file)])
        traci.start(command)
        try:
            return runtime(
                partition_route_sets, vehicle_route_info, edges_of_partitons, detailed_routes,
                rank, comm, row_sink, vehicle_options or {},
                **({"audit": audit} if audit is not None else {}),
            )
        finally:
            traci.close()
