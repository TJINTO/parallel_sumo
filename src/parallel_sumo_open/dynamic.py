from __future__ import annotations

import logging
import json
import math
import os
from collections import deque
from pathlib import Path
from types import SimpleNamespace

import libsumo as traci

from .routing import segment_vehicle_options
from .transfer import TransferLedger


logger = logging.getLogger(__name__)
STEP_PHASE = 0.5
TRANSFER_TAG = 1
FLOAT_EPSILON = 1e-9
TRACE_ENABLED = os.environ.get("PARALLEL_SUMO_TRACE", "").lower() in {"1", "true", "yes", "on"}
DISABLE_REBALANCE = os.environ.get("PARALLEL_SUMO_DISABLE_REBALANCE", "").lower() in {"1", "true", "yes", "on"}


def _env_float(name: str, default: float) -> float:
    raw_value = os.environ.get(name)
    if raw_value is None or raw_value == "":
        return default
    return float(raw_value)


DEFAULT_REBALANCE_WARMUP_STEPS = _env_float("PARALLEL_SUMO_REBALANCE_WARMUP_STEPS", 300.0)
DEFAULT_REBALANCE_THRESHOLD = _env_float("PARALLEL_SUMO_REBALANCE_THRESHOLD", 0.20)
DEFAULT_REBALANCE_GAP_STEPS = _env_float("PARALLEL_SUMO_REBALANCE_GAP_STEPS", 300.0)
DEFAULT_REBALANCE_CHECK_INTERVAL = max(1, int(_env_float("PARALLEL_SUMO_REBALANCE_CHECK_INTERVAL", 32.0)))
DEFAULT_REBALANCE_MAX_FRACTION = min(0.5, max(0.0, _env_float("PARALLEL_SUMO_REBALANCE_MAX_FRACTION", 0.25)))
POSITION_TOLERANCE = 1e-5


def _load_cpu_work_model(path):
    if not path:
        return None
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    coefficients = tuple(float(data[key]) for key in ("vehicle_seconds", "lane_seconds", "distance", "edge_events"))
    if coefficients[0] <= 0 or not all(math.isfinite(value) and value >= 0 for value in coefficients):
        raise ValueError("Rebalance CPU model requires a positive base and finite nonnegative coefficients")
    return coefficients


USE_ACTIVE_COUNT = os.environ.get("PARALLEL_SUMO_REBALANCE_METRIC") == "active_count"
CPU_WORK_MODEL = None if USE_ACTIVE_COUNT else _load_cpu_work_model(os.environ.get("PARALLEL_SUMO_REBALANCE_CPU_MODEL"))


def _estimate_cpu_work(speed, lanes, length, model):
    base, lane_cost, distance_cost, event_cost = model
    rate = base + lane_cost * lanes + distance_cost * max(speed, 0) + event_cost * 2 * max(speed, 0) / max(length, 1)
    # Quarter-base units keep equally costly groups together in the planner.
    return max(1, round(4 * rate / base))


def init_simulation(
    detailed_routes, edges_of_partitons, rank, partition_route_sets,
    vehicle_options=None,
    *,
    boundary_stop=None,
):
    vehicle_options = vehicle_options or {}
    for veh_id, (edges, depart_time) in detailed_routes.items():
        if edges_of_partitons[edges[0]] == rank:
            route_id = f"{veh_id}"
            segments = partition_route_sets[veh_id]
            traci.route.add(route_id, segments[0])
            options = {"departPos": 0, "departLane": "allowed"}
            options.update(segment_vehicle_options(
                vehicle_options.get(veh_id, {}), first=True, last=len(segments) == 1,
            ))

            traci.vehicle.add(
                vehID=veh_id,
                routeID=route_id,
                depart=depart_time,
                **options,
            )
            if boundary_stop is not None:
                explicit_departure = len(segments[0]) == 1 and (
                    str(options["departPos"]) not in {"0", "0.0", "base"}
                    or str(options.get("departSpeed", 0)) not in {"0", "0.0"}
                )
                boundary_stop(veh_id, 0, after_departure=explicit_departure)


def _coalesce_vehicle_trans_counts(all_vehicle_trans_counts):
    merged_vehicle_trans_counts = {}
    for local_dict in all_vehicle_trans_counts:
        for vid, count in local_dict.items():
            merged_vehicle_trans_counts[vid] = max(merged_vehicle_trans_counts.get(vid, 0), count)
    return merged_vehicle_trans_counts


def _get_rebalance_route(route_segments, current_edge, route_index, transfer_count):
    # Every segment is inserted without a prepended boundary edge. Indices here
    # are relative to the original segment, including any earlier rebalance offset.
    if (not route_segments or not current_edge or current_edge.startswith(":")
            or not 0 <= route_index < len(route_segments)
            or route_segments[route_index] != current_edge):
        return []
    return list(route_segments[route_index:])


def get_transfer_plan(rank, comm, vehicle_current_route_index, vehicle_trans_counts, partition_route_sets):
    active_vehicles = list(vehicle_current_route_index.keys())
    if TRACE_ENABLED:
        logger.info(
            "TRACE rank=%s entering get_transfer_plan active=%s tracked=%s",
            rank,
            len(active_vehicles),
            len(vehicle_trans_counts),
        )
    all_vehicle_ids = comm.gather(active_vehicles, root=0)
    all_vehicle_current_route_index = comm.gather(vehicle_current_route_index, root=0)
    all_vehicle_trans_counts = comm.gather(vehicle_trans_counts, root=0)

    if rank == 0:
        transfer_plan = {r: [] for r in range(comm.size)}
        merged_vehicle_trans_counts = _coalesce_vehicle_trans_counts(all_vehicle_trans_counts)

        global_vehicle_current_route_index = {}
        for local_current_route_index in all_vehicle_current_route_index:
            global_vehicle_current_route_index.update(local_current_route_index)

        size = len(all_vehicle_ids)
        all_active_nums = [len(vids) for vids in all_vehicle_ids]
        total = sum(all_active_nums)
        avg = total // size if size else 0

        surplus = []
        deficit = []
        for idx, active_num in enumerate(all_active_nums):
            delta = active_num - avg
            if delta > 0:
                surplus.append([idx, delta])
            elif delta < 0:
                deficit.append([idx, -delta])

        assigned_vids = set()
        s_ptr = 0
        d_ptr = 0
        while s_ptr < len(surplus) and d_ptr < len(deficit):
            s_rank, s_num = surplus[s_ptr]
            d_rank, d_num = deficit[d_ptr]
            move = min(s_num, d_num)

            move_vids = []
            for vid in all_vehicle_ids[s_rank]:
                if vid in assigned_vids:
                    continue
                move_vids.append(vid)
                assigned_vids.add(vid)
                if len(move_vids) == move:
                    break

            vid_route_dict = {}
            for vid in move_vids:
                if vid not in global_vehicle_current_route_index:
                    continue

                transfer_count = merged_vehicle_trans_counts.get(vid, 0)
                partition_segments = partition_route_sets.get(vid, [])
                if transfer_count >= len(partition_segments):
                    continue

                route_segs = partition_segments[transfer_count]
                route_index, lane_position, speed, lane_id, current_edge = global_vehicle_current_route_index[vid]
                new_route = _get_rebalance_route(route_segs, current_edge, route_index, transfer_count)

                if new_route:
                    vid_route_dict[vid] = {
                        "route": new_route,
                        "lane_position": lane_position,
                        "speed": speed,
                        "lane_id": lane_id,
                        "transfer_count": transfer_count,
                    }

            if vid_route_dict:
                transfer_plan[s_rank].append(("remove", vid_route_dict))
                transfer_plan[d_rank].append(("add", vid_route_dict))

            surplus[s_ptr][1] -= move
            deficit[d_ptr][1] -= move
            if surplus[s_ptr][1] == 0:
                s_ptr += 1
            if deficit[d_ptr][1] == 0:
                d_ptr += 1
    else:
        transfer_plan = None
        merged_vehicle_trans_counts = None

    transfer_plan = comm.bcast(transfer_plan, root=0)
    vehicle_trans_counts = comm.bcast(merged_vehicle_trans_counts, root=0)
    if TRACE_ENABLED:
        logger.info(
            "TRACE rank=%s leaving get_transfer_plan ops=%s tracked=%s",
            rank,
            len(transfer_plan.get(rank, [])),
            len(vehicle_trans_counts),
        )
    return transfer_plan, vehicle_trans_counts


def _compute_imbalance_index(active_counts: list[int]) -> float:
    if not active_counts:
        return 0.0
    total_active = sum(active_counts)
    if total_active <= 0 or len(active_counts) <= 1:
        return 0.0
    avg_active = total_active / len(active_counts)
    deviation_sum = sum(abs(active - avg_active) for active in active_counts)
    return deviation_sum / total_active


def _should_rebalance(
    step: float,
    last_rebalance_step: float | None,
    active_counts: list[int],
    warmup_steps: float,
    imbalance_threshold: float,
    min_rebalance_gap: float,
) -> bool:
    if step < warmup_steps:
        return False
    if last_rebalance_step is not None and (step - last_rebalance_step) < min_rebalance_gap:
        return False
    return _compute_imbalance_index(active_counts) >= imbalance_threshold


def _decide_rebalance(
    step: float,
    last_rebalance_step: float | None,
    active_counts: list[int],
    warmup_steps: float = DEFAULT_REBALANCE_WARMUP_STEPS,
    imbalance_threshold: float = DEFAULT_REBALANCE_THRESHOLD,
    min_rebalance_gap: float = DEFAULT_REBALANCE_GAP_STEPS,
) -> tuple[bool, float | None]:
    should = _should_rebalance(
        step=step,
        last_rebalance_step=last_rebalance_step,
        active_counts=active_counts,
        warmup_steps=warmup_steps,
        imbalance_threshold=imbalance_threshold,
        min_rebalance_gap=min_rebalance_gap,
    )
    return should, (step if should else last_rebalance_step)


def _safe_remove_vehicle(vehicle_id):
    if vehicle_id in traci.vehicle.getIDList():
        traci.vehicle.remove(vehicle_id)


def _safe_add_rebalanced_vehicle(
    vehicle_id,
    route,
    route_id,
    lane_position,
    speed,
    lane_index,
    *,
    lane_id=None,
    acceleration=0.0,
    speed_factor=None,
    **options,
):
    if not route:
        raise ValueError("Cannot rebalance a vehicle with an empty route")
    if vehicle_id in traci.vehicle.getLoadedIDList():
        raise ValueError(f"Rebalance destination already has loaded vehicle {vehicle_id}")
    if route_id not in traci.route.getIDList():
        traci.route.add(route_id, route)
    elif tuple(traci.route.getEdges(route_id)) != tuple(route):
        raise ValueError(f"Rebalance route cache conflict: {route_id}")
    traci.vehicle.add(
        vehicle_id,
        route_id,
        depart="now",
        departPos=lane_position,
        departSpeed=0.0,
        departLane=lane_index,
        **options,
    )
    lane_id = lane_id or f"{route[0]}_{lane_index}"
    vehicle_class = traci.vehicle.getVehicleClass(vehicle_id)
    allowed = traci.lane.getAllowed(lane_id)
    if ((allowed and vehicle_class not in allowed)
            or vehicle_class in traci.lane.getDisallowed(lane_id)):
        raise ValueError(f"Rebalance vehicle {vehicle_id} is not allowed on {lane_id}")
    traci.vehicle.moveTo(vehicle_id, lane_id, lane_position)
    traci.vehicle.setPreviousSpeed(vehicle_id, speed, acceleration)
    if speed_factor is not None:
        traci.vehicle.setSpeedFactor(vehicle_id, speed_factor)


def _should_skip_rebalance_vehicle(ledger: TransferLedger, vehicle_id: str) -> bool:
    return any(vehicle_id in getattr(ledger, name) for name in (
        "outbound_pending", "awaiting_insertion", "source_holds", "deferred_stops", "deferred_outbound",
    ))


def _rebalance_checkpoint_due(step, last_rebalance_step):
    if DISABLE_REBALANCE or step < DEFAULT_REBALANCE_WARMUP_STEPS:
        return False
    if last_rebalance_step is not None and step - last_rebalance_step < DEFAULT_REBALANCE_GAP_STEPS:
        return False
    tick = round(step - STEP_PHASE)
    return abs(step - STEP_PHASE - tick) < FLOAT_EPSILON and tick % DEFAULT_REBALANCE_CHECK_INTERVAL == 0


def _blocked_vehicle_ids(ledger, staged):
    blocked = set().union(*(set(getattr(ledger, name)) for name in (
        "outbound_pending", "awaiting_insertion", "source_holds", "deferred_stops", "deferred_outbound",
    )))
    blocked.update(incoming.vehicle_id for incoming in staged.values())
    blocked.update(ledger.rebalance_arrivals)
    # Reusing an ID removed or inserted earlier at this logical time makes the
    # normal handoff event stream ambiguous. Retry at a later checkpoint.
    blocked.update(traci.simulation.getArrivedIDList())
    blocked.update(traci.simulation.getDepartedIDList())
    return blocked


def _pending_roads(ledger, staged):
    roads = set()
    transfers = list(ledger.outbound_pending.values()) + list(ledger.awaiting_insertion.values())
    transfers += [pending for pending, _ in ledger.deferred_outbound.values()]
    transfers += list(staged.values())
    for incoming in transfers:
        if incoming.lane_id:
            roads.add(incoming.lane_id.rsplit("_", 1)[0])
        if incoming.route_segment:
            roads.add(incoming.route_segment[0])
    return roads


def _occupied_rebalance_roads(active):
    roads = set()
    for vid in active:
        edge = traci.vehicle.getRoadID(vid)
        roads.add(edge)
        if edge.startswith(":"):
            index = traci.vehicle.getRouteIndex(vid)
            route = traci.vehicle.getRoute(vid)
            roads.update(route[max(0, index):index + 2])
        elif traci.vehicle.getLanePosition(vid) < traci.vehicle.getLength(vid):
            # SUMO also occupies the preceding edge while the rear bumper has
            # not cleared it. getRoadID alone would call that edge empty.
            index = traci.vehicle.getRouteIndex(vid)
            if index > 0:
                roads.add(traci.vehicle.getRoute(vid)[index - 1])
    return roads


def _capture_rebalance_state(rank, partition_route_sets, counts, ledger, staged, compute_seconds):
    vehicle = traci.vehicle
    active = set(vehicle.getIDList())
    loaded = set(vehicle.getLoadedIDList())
    blocked = _blocked_vehicle_ids(ledger, staged)
    blocked.update(traci.simulation.getStartingTeleportIDList())
    blocked.update(traci.simulation.getEndingTeleportIDList())
    occupied = _pending_roads(ledger, staged)
    occupied.update(_occupied_rebalance_roads(active))
    road_members = {}
    eligible = {}
    work_by_vehicle = {}
    lane_counts = {}
    lane_lengths = {}
    for vid in sorted(active):
        edge = vehicle.getRoadID(vid)
        work_by_vehicle[vid] = 1
        if CPU_WORK_MODEL is not None:
            lane = vehicle.getLaneID(vid)
            if edge not in lane_counts:
                lane_counts[edge] = traci.edge.getLaneNumber(edge) if edge and not edge.startswith(":") else 1
            if lane not in lane_lengths:
                lane_lengths[lane] = traci.lane.getLength(lane) if lane else 1
            work_by_vehicle[vid] = _estimate_cpu_work(vehicle.getSpeed(vid), lane_counts[edge], lane_lengths[lane], CPU_WORK_MODEL)
        occupied.add(edge)
        road_members.setdefault(edge, []).append(vid)
        if vid in blocked or not edge or edge.startswith(":"):
            continue
        lane = vehicle.getLaneID(vid)
        count = counts.get(vid, 0)
        segments = partition_route_sets.get(vid, ())
        if not lane or not 0 <= count < len(segments):
            continue
        raw_index = vehicle.getRouteIndex(vid)
        index = raw_index + ledger.segment_route_offsets.get(vid, 0)
        route = _get_rebalance_route(segments[count], edge, index, count)
        actual_route = list(vehicle.getRoute(vid))
        if not route or actual_route[raw_index:] != route:
            continue
        position, speed = vehicle.getLanePosition(vid), vehicle.getSpeed(vid)
        acceleration, factor = vehicle.getAcceleration(vid), vehicle.getSpeedFactor(vid)
        length, min_gap = vehicle.getLength(vid), vehicle.getMinGap(vid)
        lane_length, decel = traci.lane.getLength(lane), vehicle.getDecel(vid)
        if (not all(math.isfinite(value) for value in (position, speed, acceleration, factor, length, min_gap, lane_length, decel))
                or length <= 0 or decel <= 0 or factor <= 0 or speed < 0 or min_gap < 0
                or position < length or position > lane_length):
            continue
        # A body spanning a junction or a vehicle already braking at the segment
        # end cannot safely have its boundary stop reconstructed after insertion.
        boundary_lane = ledger.boundary_lanes.get(vid, f"{segments[count][-1]}_0")
        boundary_position = max(0.01, traci.lane.getLength(boundary_lane) - 0.1)
        remaining = vehicle.getDrivingDistance(vid, segments[count][-1], boundary_position)
        braking = speed * (traci.simulation.getDeltaT() + speed / (2 * decel))
        if not math.isfinite(remaining) or remaining < 0 or remaining <= braking + 1.0:
            continue
        eligible[vid] = dict(vehicle_id=vid, route=route, lane_id=lane, current_edge=edge,
                             lane_position=position, speed=speed, acceleration=acceleration,
                             type_id=vehicle.getTypeID(vid), speed_factor=factor, length=length,
                             min_gap=min_gap, transfer_count=count, route_offset=index)
    # Future departures are loaded too. Reserve their first road rather than
    # forcing migrating traffic into a queued insertion on the target.
    for vid in loaded - active:
        queued_route = vehicle.getRoute(vid)
        if queued_route:
            occupied.add(queued_route[0])
    forbidden_roads = _pending_roads(ledger, staged)
    forbidden_roads.update(_occupied_rebalance_roads(active.difference(eligible)))
    groups = []
    for edge, members in sorted(road_members.items()):
        if edge in forbidden_roads or not all(vid in eligible for vid in members):
            continue
        vehicles = [eligible[vid] for vid in members]
        lanes = {}
        for payload in vehicles:
            lanes.setdefault(payload["lane_id"], []).append(payload)
        if any(a["lane_position"] + a["min_gap"] > b["lane_position"] - b["length"] + POSITION_TOLERANCE
               for lane in lanes.values()
               for a, b in zip(sorted(lane, key=lambda item: item["lane_position"]), sorted(lane, key=lambda item: item["lane_position"])[1:])):
            continue
        groups.append(dict(road=edge, vehicles=vehicles, work=sum(work_by_vehicle[vid] for vid in members)))
    cpu = float(compute_seconds) if compute_seconds is not None else None
    return dict(rank=rank, active_count=len(active), active_work=sum(work_by_vehicle.values()), groups=groups, loaded=loaded,
                blocked=blocked, occupied=occupied, compute_seconds=cpu, time=traci.simulation.getTime())


def _rebalance_loads(states):
    measured = [state["compute_seconds"] for state in states]
    use_cpu = (not USE_ACTIVE_COUNT
               and all(value is not None and math.isfinite(value) and value >= 0 for value in measured)
               and sum(measured) > 0)
    loads = measured if use_cpu else [state["active_count"] for state in states]
    return dict(loads=loads, metric="compute_seconds" if use_cpu else "active_count")


def _plan_count_groups(states, fraction):
    """V3 surplus/deficit matching with indivisible, verified road groups.

    Reserve destination roads and IDs before accepting a move. Keep residual
    imbalance when a group is too large or its arrival would disturb a queue.
    """
    counts = [s["active_count"] for s in states]
    average = sum(counts) // len(states)
    deficits = [max(0, average - n) for n in counts]
    occupied = [set(s["occupied"]) for s in states]
    blocked = [s["loaded"] | s["blocked"] for s in states]
    plan = []
    for source, state in enumerate(states):
        budget = min(counts[source] - average, math.floor(counts[source] * fraction))
        if budget <= 0:
            continue
        remaining = list(state["groups"])
        for target, deficit in enumerate(deficits):
            if not deficit or not budget:
                continue
            pending = []
            for group in remaining:
                amount = len(group["vehicles"])
                ids = {vehicle["vehicle_id"] for vehicle in group["vehicles"]}
                if (not amount or amount > min(deficits[target], budget)
                        or group["road"] in occupied[target] or ids & blocked[target]):
                    pending.append(group)
                    continue
                plan.append(dict(source=source, target=target, **group))
                occupied[target].add(group["road"])
                blocked[target].update(ids)
                budget -= amount
                deficits[target] -= amount
            remaining = pending
    return plan


def _plan_rebalance_groups(states):
    result = dict(plan=[], **_rebalance_loads(states))
    loads = result["loads"]
    if _compute_imbalance_index(loads) < DEFAULT_REBALANCE_THRESHOLD:
        return result
    if USE_ACTIVE_COUNT:
        result["plan"] = _plan_count_groups(states, DEFAULT_REBALANCE_MAX_FRACTION)
        return result
    predicted = list(loads)
    remaining = [math.floor(state["active_count"] * DEFAULT_REBALANCE_MAX_FRACTION) for state in states]
    assigned = set()
    reserved = [set(state["occupied"]) for state in states]
    destination_ids = [state["loaded"] | state["blocked"] for state in states]
    per_work = [loads[source] / max(state.get("active_work", state["active_count"]), 1) for source, state in enumerate(states)]
    # Equal-size road groups from the same source have equal predicted cost.
    # Keep one ordered queue per source/target/size instead of rescanning every
    # vehicle group after each greedy selection. Eligibility is fixed within a
    # checkpoint; reservations/assignments are removed lazily from queue heads.
    buckets = {}
    for source, state in enumerate(states):
        if per_work[source] <= 0:
            continue
        for order, group in enumerate(state["groups"]):
            vehicles = group["vehicles"]
            amount = len(vehicles)
            work = group.get("work", amount)
            if amount > remaining[source] or not amount:
                continue
            ids = {payload["vehicle_id"] for payload in vehicles}
            for target in range(len(states)):
                if (target == source or group["road"] in reserved[target]
                        or ids.intersection(destination_ids[target])):
                    continue
                buckets.setdefault((source, target, amount, work), deque()).append((order, group))
    while True:
        best = None
        current_score = sum(value * value for value in predicted)
        for (source, target, amount, work), candidates in buckets.items():
            if amount > remaining[source] or predicted[source] <= predicted[target]:
                continue
            while candidates and ((source, candidates[0][1]["road"]) in assigned
                                   or candidates[0][1]["road"] in reserved[target]):
                candidates.popleft()
            if not candidates:
                continue
            order, group = candidates[0]
            cost = work * per_work[source]
            score = current_score - predicted[source] ** 2 - predicted[target] ** 2
            score += (predicted[source] - cost) ** 2 + (predicted[target] + cost) ** 2
            priority = source, order, target
            if score < current_score - FLOAT_EPSILON and (best is None or (score, priority) < (best[0], best[1])):
                best = score, priority, source, target, group, cost, amount
        if best is None:
            return result
        _, _, source, target, group, cost, amount = best
        assigned.add((source, group["road"]))
        reserved[target].add(group["road"])
        remaining[source] -= amount
        predicted[source] -= cost
        predicted[target] += cost
        result["plan"].append(dict(source=source, target=target, **group))


def _clear_rebalance_vehicle_metadata(ledger, vid):
    for name in ("boundary_lanes", "deferred_stops", "segment_route_offsets"):
        getattr(ledger, name).pop(vid, None)
    ledger.source_holds.discard(vid)


def _record_rebalance_events(ledger, arrived_before, synthetic, active, last_snapshots):
    arrivals = set(traci.simulation.getArrivedIDList()) - arrived_before - synthetic
    for vid in sorted(arrivals):
        if vid not in ledger.rebalance_arrivals:
            ledger.rebalance_arrivals.append(vid)
        active.discard(vid)
        last_snapshots.pop(vid, None)


def _verify_rebalanced_vehicle(payload, ledger):
    vid = payload["vehicle_id"]
    if (vid not in traci.vehicle.getIDList()
            or traci.vehicle.getLaneID(vid) != payload["lane_id"]
            or traci.vehicle.getRoadID(vid) != payload["current_edge"]
            or not math.isclose(traci.vehicle.getLanePosition(vid), payload["lane_position"], rel_tol=0.0, abs_tol=POSITION_TOLERANCE)
            or not math.isclose(traci.vehicle.getSpeed(vid), payload["speed"], rel_tol=0.0, abs_tol=POSITION_TOLERANCE)
            or not math.isclose(traci.vehicle.getAcceleration(vid), payload["acceleration"], rel_tol=0.0, abs_tol=POSITION_TOLERANCE)
            or not math.isclose(traci.vehicle.getSpeedFactor(vid), payload["speed_factor"], rel_tol=0.0, abs_tol=POSITION_TOLERANCE)
            or traci.vehicle.getTypeID(vid) != payload["type_id"]
            or tuple(traci.vehicle.getRoute(vid)) != tuple(payload["route"])
            or traci.vehicle.getRouteIndex(vid) != 0
            or ledger.segment_route_offsets.get(vid) != payload["route_offset"]):
        raise RuntimeError(f"Rebalance destination pose verification failed: {vid}")


def _execute_rebalance_plan(plan, step, rank, comm, partition_route_sets, counts, ledger,
                            vehicle_options, edge_owners, boundary_stop, staged, active, last_snapshots):
    incoming = [payload for group in plan if group["target"] == rank for payload in group["vehicles"]]
    outgoing = [payload for group in plan if group["source"] == rank for payload in group["vehicles"]]
    error = None
    try:
        loaded = set(traci.vehicle.getLoadedIDList())
        blocked = _blocked_vehicle_ids(ledger, staged)
        occupied = _pending_roads(ledger, staged)
        occupied.update(_occupied_rebalance_roads(traci.vehicle.getIDList()))
        for payload in incoming:
            vid = payload["vehicle_id"]
            if vid in loaded or vid in blocked or payload["current_edge"] in occupied:
                raise RuntimeError(f"Rebalance destination conflict: {vid}")
        live = set(traci.vehicle.getIDList())
        for payload in outgoing:
            vid = payload["vehicle_id"]
            if (vid not in live or vid in blocked or counts.get(vid, 0) != payload["transfer_count"]
                    or traci.vehicle.getLaneID(vid) != payload["lane_id"]
                    or abs(traci.vehicle.getLanePosition(vid) - payload["lane_position"]) > POSITION_TOLERANCE):
                raise RuntimeError(f"Rebalance source changed before prepare: {vid}")
    except Exception as exc:
        error = str(exc)
    errors = comm.allgather(error)
    if any(errors):
        ledger.rebalance_stats["rejected_groups"] = ledger.rebalance_stats.get("rejected_groups", 0) + len(plan)
        logger.info("Rebalance preflight rejected step=%s errors=%s", step, errors)
        return False

    arrived_before = set(traci.simulation.getArrivedIDList())
    time_before = traci.simulation.getTime()
    created = set()
    error = None
    try:
        for payload in incoming:
            vid = payload["vehicle_id"]
            route_key = tuple(payload["route"])
            route_id = ledger.rebalance_routes.get(route_key)
            if route_id is None:
                route_id = f"rebalance_{step}_{rank}_{len(ledger.rebalance_routes)}"
                ledger.rebalance_routes[route_key] = route_id
            # Preflight guarantees absence, and no simulation step or other
            # insertion runs inside this transaction. Include pending failures.
            created.add(vid)
            ledger.rebalance_departed.add(vid)
            _safe_add_rebalanced_vehicle(
                vid, payload["route"], route_id, payload["lane_position"], payload["speed"],
                payload["lane_id"].rsplit("_", 1)[-1], lane_id=payload["lane_id"],
                acceleration=payload["acceleration"], speed_factor=payload["speed_factor"],
                **{**segment_vehicle_options(vehicle_options.get(vid, {}),
                     last=payload["transfer_count"] == len(partition_route_sets[vid]) - 1),
                   "typeID": payload["type_id"]},
            )
            ledger.segment_route_offsets[vid] = payload["route_offset"]
            boundary_stop(vid, payload["transfer_count"])
            segments = partition_route_sets[vid]
            count = payload["transfer_count"]
            needs_guard = count + 1 < len(segments) and edge_owners[segments[count + 1][0]] != rank
            if needs_guard and (vid not in ledger.boundary_lanes or not traci.vehicle.getStops(vid, 1)):
                raise RuntimeError(f"Rebalance boundary guard was not armed: {vid}")
            _verify_rebalanced_vehicle(payload, ledger)
    except Exception as exc:
        error = str(exc)
    time_changed = not math.isclose(traci.simulation.getTime(), time_before, rel_tol=0.0, abs_tol=FLOAT_EPSILON)
    if time_changed:
        error = "SUMO time changed during rebalance prepare"
    reports = comm.allgather(dict(error=error, time_changed=time_changed))
    errors = [report["error"] for report in reports]
    if any(errors):
        cleanup_error = None
        for vid in sorted(created):
            try:
                if vid in traci.vehicle.getLoadedIDList():
                    traci.vehicle.remove(vid)
                if vid in traci.vehicle.getLoadedIDList():
                    raise RuntimeError(f"Rebalance rollback left a loaded vehicle: {vid}")
                _clear_rebalance_vehicle_metadata(ledger, vid)
                active.discard(vid)
                last_snapshots.pop(vid, None)
            except Exception as exc:
                cleanup_error = str(exc)
        cleanup_errors = comm.allgather(cleanup_error)
        _record_rebalance_events(ledger, arrived_before, created, active, last_snapshots)
        ledger.rebalance_stats["rollbacks"] = ledger.rebalance_stats.get("rollbacks", 0) + 1
        ledger.rebalance_stats["last_errors"] = errors
        if any(cleanup_errors):
            raise RuntimeError(f"Rebalance rollback failed: {cleanup_errors}")
        if any(report["time_changed"] for report in reports):
            raise RuntimeError(f"Rebalance prepare changed SUMO time; stop simulation: {errors}")
        logger.warning("Rebalance rolled back step=%s errors=%s", step, errors)
        return False

    error = None
    removed = set()
    for payload in outgoing:
        vid = payload["vehicle_id"]
        try:
            traci.vehicle.remove(vid)
            if vid in traci.vehicle.getLoadedIDList():
                raise RuntimeError(f"Source remains loaded after remove: {vid}")
            removed.add(vid)
            active.discard(vid)
            last_snapshots.pop(vid, None)
            _clear_rebalance_vehicle_metadata(ledger, vid)
        except Exception as exc:
            error = str(exc)
    errors = comm.allgather(error)
    _record_rebalance_events(ledger, arrived_before, created | removed, active, last_snapshots)
    if any(errors):
        ledger.rebalance_stats["last_errors"] = errors
        raise RuntimeError(f"Rebalance commit failed; stop simulation to avoid duplicate ownership: {errors}")
    for payload in incoming:
        vid = payload["vehicle_id"]
        counts[vid] = payload["transfer_count"]
        active.add(vid)
        last_snapshots[vid] = SimpleNamespace(
            vehicle_id=vid, current_edge=payload["current_edge"], lane_id=payload["lane_id"],
            lane_position=payload["lane_position"], speed=payload["speed"],
            lane_index=payload["lane_id"].rsplit("_", 1)[-1], route_index=payload["route_offset"], pos_x=0.0, pos_y=0.0,
        )
    stats = ledger.rebalance_stats
    for key, amount in (("sent", len(outgoing)), ("received", len(incoming)), ("committed_groups", len(plan))):
        stats[key] = stats.get(key, 0) + amount
    return True


def sumo_snapshot_v3(
    step,
    rank,
    comm,
    partition_route_sets,
    vehicle_current_route_index,
    vehicle_trans_counts,
    ledger,
    last_rebalance_step,
    vehicle_options=None,
    *,
    edges_of_partitions=None,
    boundary_stop=None,
    staged_inbound_transfers=None,
    active_vehicle_ids=None,
    last_snapshots=None,
    compute_seconds=None,
):
    if not _rebalance_checkpoint_due(step, last_rebalance_step):
        return vehicle_trans_counts, last_rebalance_step
    previous_check = ledger.rebalance_stats.get("last_step")
    if previous_check is not None and step - previous_check < DEFAULT_REBALANCE_CHECK_INTERVAL:
        return vehicle_trans_counts, last_rebalance_step
    previous_attempt = ledger.rebalance_stats.get("last_attempt")
    if previous_attempt is not None and step - previous_attempt < DEFAULT_REBALANCE_GAP_STEPS:
        return vehicle_trans_counts, last_rebalance_step

    # Most checkpoints exchange only two scalars per rank. SUMO pose reads,
    # loaded IDs and road groups are needed only after an actual imbalance.
    try:
        cpu = float(compute_seconds) if compute_seconds is not None else None
    except (TypeError, ValueError):
        cpu = None
    local_load = dict(active_count=len(active_vehicle_ids) if active_vehicle_ids is not None else len(vehicle_current_route_index),
                      compute_seconds=cpu)
    loads = comm.gather(local_load, root=0)
    gate = None
    if rank == 0:
        try:
            gate = dict(error=None, **_rebalance_loads(loads))
            gate["attempt"] = _compute_imbalance_index(gate["loads"]) >= DEFAULT_REBALANCE_THRESHOLD
        except Exception as exc:
            gate = dict(error=f"Rebalance load gate failed: {exc}")
    gate = comm.bcast(gate, root=0)
    if gate["error"]:
        raise RuntimeError(gate["error"])
    stats = ledger.rebalance_stats
    stats["checkpoints"] = stats.get("checkpoints", 0) + 1
    stats.update(last_step=step, last_loads=gate["loads"], load_metric=gate["metric"])
    if not gate["attempt"]:
        return vehicle_trans_counts, last_rebalance_step
    stats.update(last_attempt=step, epoch=round(step - STEP_PHASE) // DEFAULT_REBALANCE_CHECK_INTERVAL)
    local_state = None
    error = None
    try:
        context = {"edges_of_partitions": edges_of_partitions, "boundary_stop": boundary_stop,
                   "staged_inbound_transfers": staged_inbound_transfers,
                   "active_vehicle_ids": active_vehicle_ids, "last_snapshots": last_snapshots}
        missing = [name for name, value in context.items() if value is None]
        if missing:
            raise RuntimeError(f"Safe rebalance checkpoint requires context: {', '.join(missing)}")
        local_state = _capture_rebalance_state(rank, partition_route_sets, vehicle_trans_counts, ledger,
                                              staged_inbound_transfers, cpu)
    except Exception as exc:
        error = str(exc)
    gathered = comm.gather(dict(state=local_state, error=error), root=0)
    envelope = None
    if rank == 0:
        errors = [item["error"] for item in gathered if item["error"]]
        states = [item["state"] for item in gathered]
        if not errors and any(abs(state["time"] - states[0]["time"]) > FLOAT_EPSILON for state in states):
            errors.append("Ranks have different SUMO times at rebalance checkpoint")
        try:
            envelope = dict(error=errors, **(_plan_rebalance_groups(states) if not errors else {}))
        except Exception as exc:
            envelope = dict(error=[f"Rebalance planner failed: {exc}"])
    envelope = comm.bcast(envelope, root=0)
    if envelope["error"]:
        raise RuntimeError(f"Safe rebalance checkpoint failed: {envelope['error']}")
    plan = envelope["plan"]
    if not plan:
        return vehicle_trans_counts, last_rebalance_step
    stats["planned_groups"] = stats.get("planned_groups", 0) + len(plan)
    stats["planned_vehicles"] = stats.get("planned_vehicles", 0) + sum(len(group["vehicles"]) for group in plan)
    committed = _execute_rebalance_plan(
        plan, step, rank, comm, partition_route_sets, vehicle_trans_counts, ledger, vehicle_options or {},
        edges_of_partitions, boundary_stop, staged_inbound_transfers, active_vehicle_ids, last_snapshots,
    )
    logger.info("REBALANCE rank=%s step=%s committed=%s stats=%s", rank, step, committed, stats)
    return vehicle_trans_counts, (step if committed else last_rebalance_step)
