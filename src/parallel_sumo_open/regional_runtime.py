"""Persistent road ownership, future demand and physical insertion transactions.

The physical SUMO route is an original route suffix. Guards, rather than an
artificial arrival at every partition edge, delimit the currently owned run.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, replace
import json
import math
import os
from pathlib import Path
from time import perf_counter
from zlib import crc32
from xml.etree import ElementTree as ET

from mpi4py import MPI

from .ownership import (RegionDirectory, build_region_directory, coalesce_short_connectors,
                        plan_region_moves, region_transfer_id)
from .region_migration import migrate_region
from .regional_work import RegionWorkModel
from .routing import segment_vehicle_options
from .transfer import TransferLedger, PendingTransfer, IncomingTransfer, register_outbound_transfer


LANE_CHANGE_HISTORY = tuple("laneChangeModel." + key for key in (
    "speedGainProbabilityLeft", "keepRightProbability", "lookAheadSpeed"))


def rebalance_worth_checking(compute_seconds, controller_seconds, windows):
    """An optimistic saving must cover the observed online controller cost."""
    if not compute_seconds:
        return False
    saving = max(compute_seconds) - sum(compute_seconds) / len(compute_seconds)
    return saving > 0 and saving * windows > controller_seconds


def plan_traffic_moves(directory, states, links, *, now, opening, communication_weight,
                       short_entries=None):
    """Plan from simulation state only, independent of the machine's wall clock.

    The first checkpoint can close a busy two-way boundary before either
    approach queues. Later checkpoints must relieve the peak work rank.
    """
    reports = []
    loads = [0.0] * directory.rank_count
    costs = {}
    for state in sorted(states, key=lambda s: s["rank"]):
        rank = state["rank"]
        groups = dict(sorted(state["groups"].items()))
        # No measured rates: plan_region_moves uses one common work unit.
        reports.append(dict(rank=rank, groups=groups))
        for group, row in groups.items():
            work = row.get("active_work", 0) + .5 * row.get("future_work", 0)
            loads[rank] += work
            costs[group] = work
    peak = max(loads, default=0)
    if not peak:
        return []
    if not math.isfinite(communication_weight) or communication_weight < 0:
        raise ValueError("communication_weight must be finite and nonnegative")
    if (opening or short_entries) and communication_weight > 0:
        # Count both directions, including the new cuts at the old host.
        toward = defaultdict(lambda: defaultdict(float))
        away = defaultdict(lambda: defaultdict(float))
        cuts = 0
        for group, neighbors in links.items():
            for other, count in neighbors.items():
                if group == other:
                    continue
                source, target = directory.hosts[group], directory.hosts[other]
                toward[group][target] += count
                away[other][source] += count
                if source != target:
                    cuts += count
        best = None
        for state in reports:
            source = state["rank"]
            if not opening and loads[source] < peak:
                continue
            for group, row in state["groups"].items():
                if (row.get("blocked") or row.get("pending_count") or
                        costs[group] > .5 * loads[source] or
                        now - directory.last_moved.get(group, -math.inf) < 512):
                    continue
                outgoing, incoming = toward[group], away[group]
                local = outgoing.get(source, 0) + incoming.get(source, 0)
                for target, count in outgoing.items():
                    if target == source or loads[target] + costs[group] > peak:
                        continue
                    saved = count + incoming[target] - local
                    if opening:
                        if not incoming.get(target) or saved <= .01 * cuts:
                            continue
                    else:
                        # Avoid queueing on a short receiving lane when its
                        # approach is stranded on a third, overloaded rank.
                        short = sum(n for neighbor, n in short_entries.get(group, {}).items()
                                    if directory.hosts[neighbor] == target)
                        if short <= .005 * cuts or saved < .5 * short or not costs[group]:
                            continue
                    candidate = (-saved, group, source, target)
                    if best is None or candidate < best:
                        best = candidate
        if best:
            _, group, source, target = best
            return [dict(group=group, source=source, target=target)]
    moves = plan_region_moves(directory, reports, max_moves=1, max_fraction=.5, threshold=.15,
        future_weight=.5, now=now, min_residence=512, group_links=links,
        minimum_wall_saving_seconds=0, communication_weight=communication_weight)
    if moves and costs[moves[0]["group"]] < .01 * peak:
        return []
    return moves


def advance_engine(ctx):
    """Measure only native stepping in the same wall units as migration cost.

    Windows GetThreadTimes can quantize sub-millisecond calls to zero. The
    controller must not mistake an active engine for an idle rank because of
    that clock's coarse charging intervals.
    """
    started=perf_counter()
    ctx.t.simulationStep()
    ctx.compute_seconds+=perf_counter()-started


def _read_schedule(path):
    if not path:
        return {}
    rows = json.loads(Path(path).read_text(encoding="utf-8"))
    return {round(float(row["step"]), 6): row for row in rows}


def exchange_region_batches(comm,rank,outgoing,tick,phase):
    """One small collective replaces per-peer Python sends, including empties."""
    rows=comm.allgather((tick,phase,dict(outgoing)))
    incoming=[]
    for source_tick,source_phase,batches in rows:
        if (source_tick,source_phase)!=(tick,phase):
            raise RuntimeError("Regional exchange phase or clock differs between ranks")
        incoming.extend(batches.get(rank,()))
    return incoming


def transfer_payload(pending, epoch, **options):
    """Only the suffix list is mutable. Its edge IDs can safely be shared."""
    payload = vars(pending).copy()
    del payload["started_step"]
    payload.update(kind="transfer", epoch=epoch, route_segment=pending.route_segment.copy(), **options)
    return payload


def validate_regional_demand(routes,options):
    """Fail closed for guard edge cases not yet supported by this opt-in mode."""
    for vid,full in routes.items():
        if len(set(full))!=len(full):
            raise ValueError(f"persistent_regions does not yet support literal repeated edges: {vid}; use neighbor_sync")
        for name in ("departPos","departSpeed"):
            value=str(options.get(vid,{}).get(name,"0"))
            if name=="departPos" and value=="base":
                continue
            try:
                zero=float(value)==0
            except ValueError:
                zero=False
            if not zero:
                raise ValueError(f"persistent_regions does not yet support explicit {name}={value}: {vid}; use neighbor_sync")


def _assert_same(expected, actual, path="bundle"):
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or expected.keys() != actual.keys():
            raise RuntimeError(f"Replay keys changed: {path}")
        for key in expected:
            _assert_same(expected[key], actual[key], f"{path}.{key}")
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(expected) != len(actual):
            raise RuntimeError(f"Replay length changed: {path}")
        for i, (left, right) in enumerate(zip(expected, actual)):
            _assert_same(left, right, f"{path}[{i}]")
    elif isinstance(expected, float):
        if not math.isclose(expected, actual, rel_tol=0, abs_tol=1e-6):
            raise RuntimeError(f"Replay numeric state changed: {path}: {expected} != {actual}")
    elif expected != actual:
        raise RuntimeError(f"Replay state changed: {path}: {expected} != {actual}")


class RegionRuntime:
    def __init__(self, simulation, routes, route_info, owners, detailed, rank, comm, options):
        self.s = simulation
        self.t = simulation.traci
        self.comm, self.rank = comm, rank
        self.routes = {v: list(edges) for v, (edges, _) in detailed.items()}
        validate_regional_demand(self.routes,options)
        self.departures = {v: depart for v, (_, depart) in detailed.items()}
        self.options = options
        self.route_info = route_info
        route_info.clear()
        route_info.update({v: [[e] for e in edges] for v, edges in self.routes.items()})
        if rank == 0:
            path = os.environ.get("PARALLEL_SUMO_REGION_DIRECTORY")
            if path:
                data = json.loads(Path(path).read_text())
                directory = RegionDirectory(data["groups"], data["hosts"], comm.size)
            else:
                directory = build_region_directory(self.t.simulation.getOption("net-file"),
                    self.routes, owners, comm.size,
                    regions_per_rank=int(os.environ.get("PARALLEL_SUMO_REGIONS_PER_RANK", "8")))
            directory=coalesce_short_connectors(self.t.simulation.getOption("net-file"),directory,self.routes,
                min_length=float(os.environ.get("PARALLEL_SUMO_REGION_MIN_BOUNDARY_LENGTH","15")))
        else:
            directory = None
        self.directory = comm.bcast(directory, root=0)
        self.owners = {e: self.directory.owner(e) for e in owners}
        self.ledger = TransferLedger(handoff_lookahead_seconds=2*self.t.simulation.getDeltaT())
        self.stats = self.ledger.rebalance_stats
        self.applied_by_group = {}
        self.base = self.ledger.segment_route_offsets
        self.ends = {}
        self.guards = {}
        self.lane_cache = {}
        self.route_cache = {}
        self.future = {v for v, edges in self.routes.items() if self.directory.owner(edges[0]) == rank}
        self.active = set()
        self.counts = {v: 0 for v in self.routes}
        self.step = 0.5
        self.compute_seconds = 0.0
        self.controller_seconds = 0.0
        self.history_support = {}
        model_path=os.environ.get('PARALLEL_SUMO_REGION_WORK_MODEL')
        self.work_model=RegionWorkModel.read(model_path) if model_path else None
        self.work_indices={}
        self.work_sample_time=0.0
        self.short_entries={}
        self.schedule = _read_schedule(os.environ.get("PARALLEL_SUMO_REGION_PLAN"))
        self.replay = _read_schedule(os.environ.get("PARALLEL_SUMO_REGION_REPLAY"))
        self.replaying = bool(os.environ.get("PARALLEL_SUMO_REGION_REPLAY"))
        self.enabled = simulation.ENABLE_REBALANCE
        policy = os.environ.get("PARALLEL_SUMO_REGION_POLICY", "traffic")
        if policy not in ("traffic", "elapsed"):
            raise ValueError("PARALLEL_SUMO_REGION_POLICY must be traffic or elapsed")
        self.traffic_planning = policy == "traffic"
        self.stats["planning_policy"] = policy
        self.interval = max(1,int(os.environ.get("PARALLEL_SUMO_REGION_INTERVAL", "64")))
        self.warmup = float(os.environ.get("PARALLEL_SUMO_REGION_WARMUP", "32"))
        self.horizon = float(os.environ.get("PARALLEL_SUMO_REGION_FUTURE_HORIZON", "300"))
        self.undo = None
        self.teleport_history = {}
        self.teleport_outbound = {}
        self.virtualize_requests = set()
        self.virtual_incoming = set()
        self.native_free_insertion = os.environ.get("PARALLEL_SUMO_REGION_NATIVE_FREE_INSERTION","1").lower() not in {"0","false","no","off"}
        self.synthetic_removals = {}
        self.hold_wait = {}
        self.wait_timeout = float(self.t.simulation.getOption("time-to-teleport"))
        self.rejected_until = {}
        self.edge_lengths, self.flow_bins, self.group_links, self.work_props = self._forecast()
        initial = {v:[edges] for v,edges in self.routes.items()}
        # This public hook is also the benchmark's load-exclusion boundary.
        simulation.init_simulation(detailed, self.owners, rank, initial, options,
                                   boundary_stop=self._initial_guard)

    def _forecast(self):
        """Forecast route inflow, including demand that starts in another group.

        Free-flow traversal is a load forecast only. It never advances a vehicle
        or changes its real departure. The traffic planner uses common work
        units, while the elapsed planner calibrates against native step time.
        This preparation occurs before the public initial-load timing boundary.
        """
        data=None
        if self.rank==0:
            lengths={e:self.t.lane.getLength(f"{e}_0") for e in self.directory.edge_to_group}
            travel={e:lengths[e]/max(.1,self.t.lane.getMaxSpeed(f"{e}_0")) for e in lengths}
            props={}
            if self.work_model is not None:
                root=ET.parse(self.t.simulation.getOption('net-file')).getroot()
                roads=[e for e in root.findall('edge') if 'to' in e.attrib]
                incoming=defaultdict(int)
                for edge in roads:
                    incoming[edge.get('to')]+=1
                props={e.get('id'):(len(e.findall('lane')),incoming[e.get('to')],
                       self.t.lane.getMaxSpeed(e.get('id')+'_0')) for e in roads}
            bins=defaultdict(lambda:defaultdict(float))
            links=defaultdict(lambda:defaultdict(float))
            short_limit=float(os.environ.get("PARALLEL_SUMO_REGION_MIN_BOUNDARY_LENGTH","15"))
            short_entries=defaultdict(lambda:defaultdict(int))
            for vid,full in self.routes.items():
                try:
                    clock=float(self.departures[vid])
                except ValueError:
                    continue
                previous=None
                for edge in full:
                    group=self.directory.group_for_edge(edge)
                    if previous is not None and previous!=group:
                        links[previous][group]+=1
                        if lengths[edge] < short_limit:
                            short_entries[previous][group]+=1
                    previous=group
                    end=clock+travel[edge]
                    unit=(self.work_model.free_flow_cost(props[edge][0],props[edge][2],props[edge][1],lengths[edge])
                          if self.work_model is not None else 1.0)
                    cursor=clock
                    while cursor<end:
                        slot=int(cursor//64)
                        until=min(end,(slot+1)*64)
                        bins[slot][group]+=(until-cursor)*unit
                        cursor=until
                    clock=end
            # Only rank zero plans. Group IDs survive ownership changes.
            self.short_entries={g:dict(v) for g,v in short_entries.items()}
            data=lengths,{s:dict(g) for s,g in bins.items()},{g:dict(v) for g,v in links.items()},props
        return self.comm.bcast(data,root=0)

    def now(self):
        return self.t.simulation.getTime()

    def refresh_active(self):
        # A removed and reconstructed ID can occur in both event lifetimes.
        # SUMO's current physical list is authoritative for region ownership.
        self.active.clear()
        self.active.update(self.t.vehicle.getIDList())
        self.future.difference_update(self.active)

    def _index(self, vid):
        return self.base.get(vid, 0) + max(0,self.t.vehicle.getRouteIndex(vid))

    def _initial_guard(self, vid, segment_index, *, after_departure=False):
        self.base[vid] = 0
        self._guard(vid, 0, defer=after_departure)

    def _lane(self, vid, end):
        full = self.routes[vid]
        edge = full[end-1]
        cls = self.t.vehicle.getVehicleClass(vid)
        # A guard must not force a lane that immediately loses the vehicle's
        # route at a short downstream connector. Keep this geometric ranking
        # bounded; SUMO still performs the actual lane changes and safety checks.
        window=tuple(full[end-1:end+8])
        key = 'guard',window,cls
        if key not in self.lane_cache:
            data=[self._guard_lane_data(road,cls) for road in window]
            scores={lane:data[-1][0] for lane in data[-1][1]}
            immediate=set()
            for offset in range(len(data)-2,-1,-1):
                length,lanes=data[offset]
                previous={}
                for lane,(_,_,links) in lanes.items():
                    reachable=[scores[link[0]] for link in links if link[0] in scores
                               and (not link[4] or self._guard_lane_allowed(link[4],cls))]
                    previous[lane]=length+max(reachable,default=0)
                    if offset==0 and reachable:
                        immediate.add(lane)
                scores=previous
            lanes=data[0][1]
            # A later lateral change can still make the route feasible. A
            # partial direct path ranks candidates; it never rejects all of them.
            eligible=immediate or set(lanes)
            best=max((scores[lane] for lane in eligible),default=0)
            self.lane_cache[key]=[(index,pos) for lane,(index,pos,_) in lanes.items()
                if lane in eligible and math.isclose(scores[lane],best,abs_tol=1e-8,rel_tol=0)]
        candidates = self.lane_cache[key]
        if not candidates:
            raise RuntimeError(f"No continuing boundary lane for {vid} at {edge}")
        i,pos = candidates[crc32(vid.encode()) % len(candidates)]
        return end, f"{edge}_{i}", edge, i, pos

    def _guard_lane_allowed(self,lane,cls):
        key='permission',lane,cls
        if key not in self.lane_cache:
            permitted=self.t.lane.getAllowed(lane)
            self.lane_cache[key]=(not permitted or cls in permitted) and cls not in self.t.lane.getDisallowed(lane)
        return self.lane_cache[key]

    def _guard_lane_data(self,edge,cls):
        key='topology',edge,cls
        if key not in self.lane_cache:
            length=self.t.lane.getLength(edge+'_0')
            lanes={}
            for index in range(self.t.edge.getLaneNumber(edge)):
                lane=f'{edge}_{index}'
                if self._guard_lane_allowed(lane,cls):
                    lanes[lane]=(index,max(.01,self.t.lane.getLength(lane)-.1),self.t.lane.getLinks(lane))
            self.lane_cache[key]=length,lanes
        return self.lane_cache[key]

    def _clear_guard(self, vid):
        if vid in self.guards:
            if self.t.vehicle.getStops(vid,1):
                self.t.vehicle.replaceStop(vid,0,"")
            self.guards.pop(vid,None)
        self.ledger.boundary_lanes.pop(vid,None)
        self.ledger.deferred_stops.pop(vid,None)

    def _guard(self, vid, index, hosts=None, *, defer=False):
        end = self.directory.run_end(self.routes[vid], index, self.rank, hosts)
        self.ends[vid] = end
        old = self.guards.get(vid)
        if old and old[0] == end:
            return
        self._clear_guard(vid)
        if end == len(self.routes[vid]):
            return
        guard = self._lane(vid,end)
        self.guards[vid] = guard
        _, lane, edge, lane_idx, position = guard
        if vid not in self.ledger.outbound_pending:
            self.ledger.boundary_lanes[vid] = lane
        earlier = next((i for i in range(end-2,index-1,-1) if self.routes[vid][i] == edge), -1)
        if earlier >= index or defer:
            self.ledger.deferred_stops[vid] = (earlier,edge,lane_idx,position)
        else:
            self.t.vehicle.setStop(vid,edge,pos=position,laneIndex=lane_idx,duration=1_000_000)

    def _arm_guards(self,snapshots):
        for snap in snapshots:
            stop = self.ledger.deferred_stops.get(snap.vehicle_id)
            if stop is None or snap.route_index <= stop[0]:
                continue
            _,edge,lane_idx,pos = stop
            # A too-close explicit departure must transfer immediately instead
            # of acquiring an unreachable stop behind its braking distance.
            distance = self.t.vehicle.getDrivingDistance(snap.vehicle_id,edge,pos)
            braking = snap.speed*(self.t.simulation.getDeltaT()+snap.speed/(2*self.t.vehicle.getDecel(snap.vehicle_id)))
            if distance > braking or snap.speed < .1:
                self.t.vehicle.setStop(snap.vehicle_id,edge,pos=pos,laneIndex=lane_idx,duration=1_000_000)
                self.ledger.deferred_stops.pop(snap.vehicle_id,None)

    def _add(self, vid, index, *, future=False, factor=None, type_id=None, hosts=None, guard=True, native_virtual=False):
        route_id = self.s._ensure_route_cached(self.routes[vid][index:], self.route_cache, self.t)
        opts = segment_vehicle_options(self.options.get(vid,{}),first=future,last=True)
        if type_id:
            opts["typeID"] = type_id
        if future:
            depart = self.departures[vid]
            try:
                if float(depart) < self.now():
                    depart = "now"
            except ValueError:
                pass
            args = dict(depart=depart,departPos=0,departLane="allowed")
            args.update(opts)
        else:
            free=native_virtual and self.native_free_insertion
            args = dict(depart="now",departPos="free" if free else 0,
                        departLane="best" if free else "allowed",departSpeed="max",**opts)
        self.t.vehicle.add(vid,routeID=route_id,**args)
        self.base[vid] = index
        self.counts[vid] = index
        if native_virtual:
            self.virtual_incoming.add(vid)
        else:
            self.virtual_incoming.discard(vid)
        if factor is not None:
            self.t.vehicle.setSpeedFactor(vid,factor)
        if guard:
            self._guard(vid,index,hosts)

    def _forget(self,vid):
        getattr(self,'work_indices',{}).pop(vid,None)
        self.active.discard(vid)
        self.future.discard(vid)
        self.base.pop(vid,None)
        self.ends.pop(vid,None)
        self.guards.pop(vid,None)
        self.ledger.boundary_lanes.pop(vid,None)
        self.ledger.deferred_stops.pop(vid,None)
        self.ledger.source_holds.discard(vid)
        self.hold_wait.pop(vid,None)
        self.virtualize_requests.discard(vid)
        self.virtual_incoming.discard(vid)

    def recover_boundary_waits(self):
        """Apply native waiting timeout to our artificial planned-stop holders.

        Scheduled stops do not count toward SUMO's ordinary waiting timeout.
        Removing only the upstream occupation preserves the already queued
        destination, its insertion safety checks and its deferred actual ACK.
        Non-positive native timeout disables this recovery too.
        """
        if self.wait_timeout<=0:
            return
        for vid in list(self.ledger.source_holds):
            if self.t.vehicle.getSpeed(vid)>.1:
                self.hold_wait.pop(vid,None)
                continue
            since=self.hold_wait.setdefault(vid,self.now())
            if self.now()-since>=self.wait_timeout:
                self._remove(vid)
                if self.native_free_insertion:
                    self.virtualize_requests.add(vid)
                self.stats["boundary_wait_recoveries"]=self.stats.get("boundary_wait_recoveries",0)+1

    def recover_teleports(self, arrived):
        """End virtual travel at this ownership boundary, never beyond it.

        SUMO aborts upcoming stops while teleporting. A full original route would
        otherwise silently continue through foreign roads inside the old engine.
        As with a teleport beyond a truncated local route, retain the transfer
        record and let the downstream engine queue the vehicle normally.
        """
        synthetic=set()
        for vid in self.t.simulation.getStartingTeleportIDList():
            end=self.ends.get(vid,len(self.routes.get(vid,())))
            if end>=len(self.routes[vid]):
                continue
            self.teleport_history[vid]=(self.step,self._index(vid),self.t.vehicle.getRoadID(vid))
            existing=self.ledger.outbound_pending.get(vid)
            if existing is None:
                guard=self.guards[vid]
                target=self.directory.owner(self.routes[vid][end])
                tid=region_transfer_id(vid,end,self.rank,target,self.directory.epoch)
                pending=PendingTransfer(tid,vid,self.rank,target,end,guard[1],guard[4],0,
                                        self.routes[vid][end:],self.step)
                register_outbound_transfer(self.ledger,pending)
                self.teleport_outbound[vid]=dict(speed_factor=self.t.vehicle.getSpeedFactor(vid),
                                                type_id=self.t.vehicle.getTypeID(vid),native_virtual=True)
            self._remove(vid)
            if existing is not None and self.native_free_insertion:
                self.virtualize_requests.add(vid)
            synthetic.add(vid)
            self.stats["teleport_boundary_recoveries"]=self.stats.get("teleport_boundary_recoveries",0)+1
        # Removing a hidden teleporting vehicle may emit its synthetic arrival
        # in the following SUMO step instead of the current call.
        synthetic.update(self.ledger.outbound_pending.keys()-self.ledger.source_holds)
        return tuple(v for v in arrived if v not in synthetic)

    def _remove(self,vid):
        before = set(self.t.simulation.getArrivedIDList())
        self.t.vehicle.remove(vid)
        self.synthetic_removals[vid]=self.now()+self.t.simulation.getDeltaT()
        late = set(self.t.simulation.getArrivedIDList()) - before - {vid}
        self.ledger.rebalance_arrivals.extend(sorted(late))
        if late:
            self.active.clear()
            self.active.update(self.t.vehicle.getIDList())
        self._forget(vid)

    def filter_arrivals(self,arrived):
        self.synthetic_removals={v:end for v,end in self.synthetic_removals.items() if end>=self.now()}
        virtual=self.ledger.outbound_pending.keys()-self.ledger.source_holds
        # A re-created queue may depart and finish its short final suffix in the
        # same step as an older removal notification. An actual new departure
        # retires the old lifetime for arrival filtering; an ID still physically
        # alive can only have a synthetic old-lifetime arrival notification.
        departed=set(self.t.simulation.getDepartedIDList())-self.ledger.rebalance_departed
        retired=self.synthetic_removals.keys()-departed
        return tuple(v for v in dict.fromkeys(arrived) if v not in retired and v not in virtual and v not in self.active)

    def _record(self,vid):
        history = self._lane_change_history(vid)
        if history is None:
            raise RuntimeError(f"Cannot restore lane-change history for {vid}")
        return dict(vehicle_id=vid,index=self._index(vid),lane_id=self.t.vehicle.getLaneID(vid),
            lane_position=self.t.vehicle.getLanePosition(vid),speed=self.t.vehicle.getSpeed(vid),
            acceleration=self.t.vehicle.getAcceleration(vid),type_id=self.t.vehicle.getTypeID(vid),
            speed_factor=self.t.vehicle.getSpeedFactor(vid),
            lane_change_history=history,
            hold_since=self.hold_wait.get(vid),
            pending=asdict(self.ledger.outbound_pending[vid]) if vid in self.ledger.outbound_pending else None)

    def _lane_change_history(self,vid):
        try:
            return {key: self.t.vehicle.getParameter(vid,key) for key in LANE_CHANGE_HISTORY}
        except Exception:
            return None

    def _restore_lane_change(self,vid,history):
        # moveTo resets LC2013 history, so restoration must follow moveTo.
        for key,value in history.items():
            self.t.vehicle.setParameter(vid,key,value)
        for key,value in history.items():
            if not math.isclose(float(self.t.vehicle.getParameter(vid,key)),float(value),abs_tol=1e-10,rel_tol=0):
                raise RuntimeError(f"Lane-change history failed verification: {vid} {key}")

    def _state_blockers(self,hosts=None):
        """Do not reconstruct state SUMO's public API cannot faithfully restore.

        Past-due requests would lose their insertion priority. An incoming
        queue may only disappear when co-location retains its physical source;
        preflight on that source separately rejects a hidden/virtual lifetime.
        """
        blocked = {}
        for vid in self.active:
            edge=self.routes[vid][self._index(vid)]
            group=self.directory.group_for_edge(edge)
            if self.t.vehicle.getWaitingTime(vid)>0:
                blocked[group]=f"Native waiting state cannot be restored: {vid}"
                continue
            if self.t.vehicle.getStopState(vid)&1:
                blocked[group]=f"Reached stop state cannot be restored: {vid}"
                continue
            type_id=self.t.vehicle.getTypeID(vid)
            if type_id not in self.history_support:
                self.history_support[type_id]=self._lane_change_history(vid) is not None
            if not self.history_support[type_id]:
                blocked[group]=f"Lane-change model history cannot be restored: {vid}"
                continue
            if abs(self.t.vehicle.getLateralSpeed(vid))>1e-9 or self.t.vehicle.getActionStepLength(vid)>self.t.simulation.getDeltaT():
                blocked[group]=f"Native lateral/action history cannot be restored: {vid}"
                continue
            for direction in (-1,1):
                before,after=self.t.vehicle.getLaneChangeState(vid,direction)
                state=before|after
                if state & (1<<30):
                    # SUMO retains UNKNOWN for a direction with no neighbor.
                    lane=self.t.vehicle.getLaneIndex(vid)+direction
                    if not 0<=lane<self.t.edge.getLaneNumber(edge):
                        state &= ~(1<<30)
                if state & ~1:  # STAY is the only history-free evaluated state.
                    blocked[group]=f"Native lane-change interaction cannot be restored: {vid}"
                    break
        for vid in self.future:
            try:
                due=float(self.departures[vid])<=self.now()
            except ValueError:
                due=True
            if due:
                blocked[self.directory.group_for_edge(self.routes[vid][0])]=f"Existing departure queue priority cannot be restored: {vid}"
        for vid,inc in self.ledger.awaiting_insertion.items():
            edge=self.routes[vid][inc.transfer_count]
            if hosts is not None and self.directory.owner(edge,hosts)==self.directory.owner(inc.lane_id.rsplit('_',1)[0],hosts):
                # Moving an active source onto its existing destination queue
                # would call moveTo on that queued copy. A later rollback
                # cannot put it back at the same insertion-control position.
                # The opposite direction retains the physical source and only
                # deletes the redundant queue after the global commit vote.
                if self.directory.owner(edge,hosts)==self.rank:
                    source_group=self.directory.group_for_edge(inc.lane_id.rsplit('_',1)[0])
                    blocked[source_group]=f"Queued co-location cannot preserve rollback priority: {vid}"
                continue
            blocked[self.directory.group_for_edge(edge)]=f"Existing insertion queue priority cannot be restored: {vid}"
        return blocked

    def _queued_record(self,vid,kind):
        row = dict(vehicle_id=vid,index=self.base.get(vid,0),type_id=self.t.vehicle.getTypeID(vid),
                   speed_factor=self.t.vehicle.getSpeedFactor(vid),native_virtual=vid in self.virtual_incoming)
        if kind == "incoming":
            row["incoming"] = asdict(self.ledger.awaiting_insertion[vid])
        return row

    def export_region(self,move,hosts):
        group = move["group"]
        normal = self.directory.groups[group]
        active = []
        for vid in sorted(self.active):
            index = self._index(vid)
            if self.routes[vid][index] in normal:
                active.append(self._record(vid))
        return dict(active=active,applied=sorted(self.applied_by_group.get(group,())),
            future=[self._queued_record(v,"future") for v in sorted(self.future)
                    if self.routes[v][0] in normal],
            incoming=[self._queued_record(v,"incoming") for v,inc in sorted(self.ledger.awaiting_insertion.items())
                      if self.routes[v][inc.transfer_count] in normal])

    def _safe_boundary(self,vid,index,end):
        old = self.guards.get(vid)
        if end == len(self.routes[vid]) or (old and old[0]==end):
            return
        _,lane,edge,_,pos = self._lane(vid,end)
        # If the new end is an unpassed repeated occurrence, it is not yet armed.
        if edge in self.routes[vid][index:end-1]:
            return
        distance = self.t.vehicle.getDrivingDistance(vid,edge,pos)
        speed = self.t.vehicle.getSpeed(vid)
        braking = speed*(self.t.simulation.getDeltaT()+speed/(2*self.t.vehicle.getDecel(vid)))
        if distance < braking + .5:
            raise RuntimeError(f"Unsafe new boundary for {vid} ({distance:.3f} < {braking:.3f})")

    def preflight_region(self,move,bundle,hosts):
        self.undo = dict(created=[],reused={},reused_touched=set(),changed={},guarded=set(),target_active=[],target_future=[],target_incoming=[],counts=dict(self.counts))
        reason=self._state_blockers(hosts).get(move['group'])
        if reason:
            raise RuntimeError(reason)
        moved = {r["vehicle_id"] for r in bundle["active"]}
        for vid in self.t.vehicle.getTeleportingIDList():
            if any(self.directory.group_for_edge(e)==move["group"]
                   for e in self.routes[vid][self._index(vid):]):
                raise RuntimeError(f"Native teleport {vid} still traverses moving group {move['group']}")
        for vid,pending in self.ledger.outbound_pending.items():
            if vid not in self.active:
                source_group=self.directory.group_for_edge(pending.lane_id.rsplit("_",1)[0])
                source=self.directory.owner(pending.lane_id.rsplit("_",1)[0],hosts)
                target=self.directory.owner(self.routes[vid][pending.transfer_count],hosts)
                if source_group==move["group"] or source==target:
                    raise RuntimeError(f"Teleport recovery {vid} is awaiting insertion")
        # Hidden teleport state and a body straddling groups cannot be restored.
        for vid in sorted(self.active):
            index = self._index(vid)
            full = self.routes[vid]
            road = self.t.vehicle.getRoadID(vid)
            group = self.directory.group_for_edge(full[index])
            if road.startswith(":"):
                other = self.directory.group_for_edge(full[min(index+1,len(full)-1)])
                if move["group"] in (group,other) and group != other:
                    raise RuntimeError(f"Vehicle {vid} spans moving junction")
            elif not road and move["group"] in {self.directory.group_for_edge(e) for e in full[index:]}:
                raise RuntimeError(f"Vehicle {vid} is teleporting")
            elif index>0 and self.t.vehicle.getLanePosition(vid)<self.t.vehicle.getLength(vid):
                previous=self.directory.group_for_edge(full[index-1])
                if previous!=group and move["group"] in (previous,group):
                    raise RuntimeError(f"Vehicle {vid} body spans moving group")
            if vid in moved and self.rank==move["source"]:
                end=self.directory.run_end(full,index,move["target"],hosts)
                self._safe_boundary(vid,index,end)
                continue
            if self.directory.owner(full[index],hosts)!=self.rank:
                raise RuntimeError(f"Unexported active vehicle {vid} would change owner")
            end=self.directory.run_end(full,index,self.rank,hosts)
            if end!=self.ends.get(vid):
                if self.t.vehicle.getStopState(vid)&1:
                    raise RuntimeError(f"Reached guard cannot be changed or rolled back faithfully: {vid}")
                self._safe_boundary(vid,index,end)
                self.undo["changed"][vid]=(index,self.guards.get(vid))
        if self.rank==move["target"]:
            loaded=set(self.t.vehicle.getLoadedIDList())
            for kind in ("active","future","incoming"):
                for row in bundle[kind]:
                    vid=row["vehicle_id"]
                    if vid not in loaded:
                        continue
                    # A held source and its queued downstream copy collapse
                    # into the surviving physical active vehicle on co-location.
                    if kind=="active" and vid in self.ledger.awaiting_insertion and row["pending"]:
                        self.undo["reused"][vid]=self._queued_record(vid,"incoming")
                    elif kind=="incoming" and vid in self.ledger.outbound_pending and vid in self.active:
                        pass
                    else:
                        raise RuntimeError(f"Destination ID conflict: {vid}")

    def prepare_region(self,move,bundle,hosts):
        for kind in ("active","future","incoming"):
            for row in bundle[kind]:
                vid=row["vehicle_id"]
                if kind=="incoming" and vid in self.active:
                    continue
                if vid in self.undo["reused"]:
                    continue
                self.undo["created"].append(vid)
                self._add(vid,row["index"],future=kind=="future",factor=row["speed_factor"],type_id=row["type_id"],hosts=hosts,guard=kind!="active",native_virtual=row.get("native_virtual",False))
                # Ownership preparation of a queued car is not an insertion ACK.
                if vid not in self.t.vehicle.getLoadedIDList() or vid in self.t.vehicle.getIDList():
                    raise RuntimeError(f"Prepared queue state is not durable: {vid}")
        return self.undo

    def verify_projection(self,hosts,exclude=()):
        excluded=set(exclude)
        for vid in self.t.vehicle.getIDList():
            if vid in excluded:
                continue
            full=self.routes[vid]
            base=self.base.get(vid,0)
            engine=list(self.t.vehicle.getRoute(vid))
            if engine!=full[base:]:
                raise RuntimeError(f"Route projection mismatch: rank={self.rank} vid={vid} base={base} engine={engine} expected={full[base:]}")
            index=self._index(vid)
            end=self.directory.run_end(full,index,self.rank,hosts)
            guard=self.guards.get(vid)
            if (self.directory.owner(full[index],hosts)!=self.rank or self.ends.get(vid)!=end
                or (end<len(full) and (guard is None or guard[0]!=end))
                or (end==len(full) and guard is not None)):
                raise RuntimeError(f"Guard projection mismatch: rank={self.rank} vid={vid} index={index} expected_end={end} actual_end={self.ends.get(vid)} guard={guard}")
        for vid in self.t.vehicle.getTeleportingIDList():
            if any(self.directory.owner(e,hosts)!=self.rank for e in self.routes[vid][self._index(vid):]):
                raise RuntimeError(f"Hidden teleport projection mismatch: rank={self.rank} vid={vid}")

    def activate_region(self,move,bundle,hosts,token):
        for vid,(index,old) in self.undo["changed"].items():
            self._guard(vid,index,hosts)
        for row in bundle["active"] if self.rank==move["target"] else []:
            vid=row["vehicle_id"]
            if vid in self.undo["reused"]:
                self.undo["reused_touched"].add(vid)
                self._clear_guard(vid)
                self.t.vehicle.setRoute(vid,self.routes[vid][row["index"]:])
                self.base[vid]=row["index"]
            self.t.vehicle.moveTo(vid,row["lane_id"],row["lane_position"])
            self.t.vehicle.setPreviousSpeed(vid,row["speed"],row["acceleration"])
            self.t.vehicle.setSpeedFactor(vid,row["speed_factor"])
            self._restore_lane_change(vid,row["lane_change_history"])
            self._guard(vid,row["index"],hosts)
            if (vid not in self.t.vehicle.getIDList() or self.t.vehicle.getLaneID(vid)!=row["lane_id"]
                or abs(self.t.vehicle.getLanePosition(vid)-row["lane_position"])>1e-5
                or abs(self.t.vehicle.getSpeed(vid)-row["speed"])>1e-5
                or abs(self.t.vehicle.getAcceleration(vid)-row["acceleration"])>1e-5
                or abs(self.t.vehicle.getSpeedFactor(vid)-row["speed_factor"])>1e-5
                or self.t.vehicle.getTypeID(vid)!=row["type_id"]
                or self._index(vid)!=row["index"]):
                raise RuntimeError(f"Active destination pose failed verification: {vid}")
            self.undo["target_active"].append(vid)
        # Queued guard routing must also use the previewed ownership directory.
        for kind in ("future","incoming") if self.rank==move["target"] else []:
            for row in bundle[kind]:
                if row["vehicle_id"] not in self.active:
                    self._guard(row["vehicle_id"],row["index"],hosts)
        actual_active=set(self.t.vehicle.getIDList())
        for vid in sorted((self.future | self.ledger.awaiting_insertion.keys())-actual_active):
            index=self.base.get(vid,0)
            if self.directory.owner(self.routes[vid][index],hosts)==self.rank:
                self._guard(vid,index,hosts)
        self.verify_projection(hosts,exclude=[r["vehicle_id"] for r in bundle["active"]]
                               if self.rank==move["source"] else ())

    def rollback_region(self,move,bundle,hosts,token):
        if self.undo is None:
            return
        if self.rank==move["target"]:
            loaded=set(self.t.vehicle.getLoadedIDList())
            for vid in self.undo["created"]:
                if vid in loaded:
                    self._remove(vid)
            for vid,row in self.undo["reused"].items():
                if vid not in self.undo["reused_touched"]:
                    continue
                if vid in self.t.vehicle.getLoadedIDList():
                    self._remove(vid)
                self._add(vid,row["index"],factor=row["speed_factor"],type_id=row["type_id"],native_virtual=row.get("native_virtual",False))
        for vid,(index,old) in self.undo["changed"].items():
            self._guard(vid,index)
        # Retained future queues may already have acquired a different guard.
        actual_active=set(self.t.vehicle.getIDList())
        for vid in sorted((self.future | self.ledger.awaiting_insertion.keys())-actual_active):
            self._guard(vid,self.base.get(vid,0))
        self.ledger.rebalance_departed.update(self.undo["created"])
        self.ledger.rebalance_departed.update(self.undo["reused"])
        self.counts.clear()
        self.counts.update(self.undo["counts"])
        self.verify_projection(self.directory.hosts)

    def commit_region(self,move,bundle,hosts,token):
        if self.rank==move["source"]:
            for kind in ("active","future","incoming"):
                for row in bundle[kind]:
                    vid=row["vehicle_id"]
                    self._remove(vid)
                    self.ledger.outbound_pending.pop(vid,None)
                    self.ledger.awaiting_insertion.pop(vid,None)
        if self.rank==move["target"]:
            for row in bundle["active"]:
                vid=row["vehicle_id"]
                self.active.add(vid)
                self.counts[vid]=row["index"]
                self.ledger.rebalance_departed.add(vid)
                if row.get("hold_since") is not None:
                    self.hold_wait[vid]=row["hold_since"]
                if row["pending"]:
                    self.ledger.outbound_pending[vid]=PendingTransfer(**row["pending"])
            for row in bundle["future"]:
                self.future.add(row["vehicle_id"])
            for row in bundle["incoming"]:
                if row["vehicle_id"] not in self.active:
                    self.ledger.awaiting_insertion[row["vehicle_id"]]=IncomingTransfer(**row["incoming"])

    def finish_region(self,move,bundle,hosts):
        self.owners.update({e:self.directory.owner(e) for e in self.directory.groups[move["group"]]})
        for name in ("outbound_pending","awaiting_insertion"):
            items=getattr(self.ledger,name)
            for vid,old in list(items.items()):
                source=self.directory.owner(old.lane_id.rsplit("_",1)[0])
                target=self.directory.owner(self.routes[vid][old.transfer_count])
                if source==target:
                    items.pop(vid)
                    self.ledger.source_holds.discard(vid)
                    self.hold_wait.pop(vid,None)
                    if vid in self.active and vid in self.guards:
                        self.ledger.boundary_lanes[vid]=self.guards[vid][1]
                else:
                    items[vid]=replace(old,from_rank=source,to_rank=target)
                    if name=="outbound_pending":
                        self.ledger.boundary_lanes.pop(vid,None)
                        if vid in self.active:
                            self.ledger.source_holds.add(vid)
        # Only this group's durable tombstones move. Broadcasting unrelated
        # lifetime history makes long runs grow quadratically in traffic.
        self.ledger.applied_transfers.update(bundle["applied"])
        self.applied_by_group.setdefault(move["group"],set()).update(bundle["applied"])

    def _load_state(self):
        groups=defaultdict(lambda:dict(active_work=0.0,future_work=0.0,pending_count=0,blocked=False))
        model=getattr(self,'work_model',None)
        features=defaultdict(lambda:[0.0]*8)
        occupied=defaultdict(set)
        observed={}
        elapsed=max(self.t.simulation.getDeltaT(),self.now()-getattr(self,'work_sample_time',0))
        for gid in self._state_blockers():
            groups[gid]['blocked']=True
        for vid in self.t.vehicle.getTeleportingIDList():
            for edge in self.routes[vid][self._index(vid):]:
                gid=self.directory.group_for_edge(edge)
                if self.directory.hosts[gid]==self.rank:
                    groups[gid]["blocked"]=True
        for vid in self.active:
            idx=self._index(vid)
            gid=self.directory.group_for_edge(self.routes[vid][idx])
            if self.directory.hosts[gid]!=self.rank:
                raise RuntimeError(f"Foreign active region: rank={self.rank} vid={vid} step={self.step} index={idx} base={self.base.get(vid)} raw={self.t.vehicle.getRouteIndex(vid)} road={self.t.vehicle.getRoadID(vid)} expected={self.routes[vid][idx]} owner={self.directory.hosts[gid]} end={self.ends.get(vid)} guard={self.guards.get(vid)} pending={vid in self.ledger.outbound_pending} deferred={self.ledger.deferred_stops.get(vid)} stops={self.t.vehicle.getStops(vid)} teleport={self.teleport_history.get(vid)}")
            groups[gid]["active_work"]+=1
            full=self.routes[vid]
            road=self.t.vehicle.getRoadID(vid)
            if model is not None:
                lane=self.t.vehicle.getLaneID(vid)
                position=self.t.vehicle.getLanePosition(vid)
                speed=max(0,self.t.vehicle.getSpeed(vid))
                nlanes,degree,_=self.work_props[full[idx]]
                values=features[gid]
                values[0]+=1
                values[1]+=nlanes
                values[2]+=speed
                values[4]+=(degree if lane.startswith(':') or self.edge_lengths[full[idx]]-position<=max(20,3*speed) else 0)
                occupied[gid].add(lane)
                previous=self.work_indices.get(vid)
                if previous is None:
                    values[7]+=1/elapsed
                elif idx>previous:
                    for edge in full[previous+1:idx+1]:
                        traversed=self.directory.group_for_edge(edge)
                        if self.directory.hosts[traversed]==self.rank:
                            features[traversed][7]+=1/elapsed
                observed[vid]=idx
            if not road or road.startswith(":"):
                groups[gid]["blocked"]=True
                if idx+1<len(full):
                    other=self.directory.group_for_edge(full[idx+1])
                    if self.directory.hosts[other]==self.rank:
                        groups[other]["blocked"]=True
                continue
            if model is None:
                position=self.t.vehicle.getLanePosition(vid)
            if idx and position<self.t.vehicle.getLength(vid):
                previous=self.directory.group_for_edge(full[idx-1])
                if previous!=gid:
                    groups[gid]["blocked"]=True
                    if self.directory.hosts[previous]==self.rank:
                        groups[previous]["blocked"]=True
            if model is None:
                speed=self.t.vehicle.getSpeed(vid)
            braking=speed*(self.t.simulation.getDeltaT()+speed/(2*self.t.vehicle.getDecel(vid)))+.5
            distance=self.edge_lengths[full[idx]]-position
            cursor=idx
            last=gid
            # Lock every currently local group frontier inside braking range.
            # Moving either side would create an unreachable new guard.
            while cursor+1<self.ends.get(vid,len(full)) and distance<=braking:
                following=self.directory.group_for_edge(full[cursor+1])
                if following!=last:
                    groups[last]["blocked"]=True
                    groups[following]["blocked"]=True
                cursor+=1
                distance+=self.edge_lengths[full[cursor]]
                last=following
        begin=self.now()
        end=begin+self.horizon
        for slot in range(int(begin//64),int(end//64)+1):
            fraction=max(0,min(end,(slot+1)*64)-max(begin,slot*64))/64
            for gid,work in self.flow_bins.get(slot,{}).items():
                if self.directory.hosts[gid]==self.rank:
                    groups[gid]["future_work"]+=fraction*work/self.horizon
        # Pending insertion contributes to forecast demand. The existing
        # queue remains pinned unless co-location can preserve its priority.
        for vid,incoming in self.ledger.awaiting_insertion.items():
            gid=self.directory.group_for_edge(self.routes[vid][incoming.transfer_count])
            if model is None:
                groups[gid]["future_work"]+=1
        for vid,pending in self.ledger.outbound_pending.items():
            if vid not in self.active:
                gid=self.directory.group_for_edge(pending.lane_id.rsplit("_",1)[0])
                groups[gid]["blocked"]=True
                if model is None:
                    groups[gid]["active_work"]+=1
        if model is not None:
            for vid in self.t.simulation.getPendingVehicles():
                gid=self.directory.group_for_edge(self.routes[vid][self.base.get(vid,0)])
                features[gid][5]+=1
            for vid in self.t.vehicle.getTeleportingIDList():
                features[self.directory.group_for_edge(self.routes[vid][self._index(vid)])][6]+=1
            for gid,lanes in occupied.items():
                features[gid][3]=len(lanes)
            for gid in groups.keys()|features.keys():
                groups[gid]['active_work']=model.cost(features[gid])
            self.work_indices=observed
            self.work_sample_time=self.now()
        for gid,until in self.rejected_until.items():
            if until>self.now() and self.directory.hosts[gid]==self.rank:
                groups[gid]["blocked"]=True
        return dict(rank=self.rank,compute_seconds=self.compute_seconds,groups=dict(groups))

    def checkpoint(self):
        if not self.enabled:
            return
        key=round(self.step,6)
        prescribed=self.replay.get(key) if self.replaying else self.schedule.get(key)
        if self.replaying or self.schedule:
            if prescribed is None:
                return
            if "move" in prescribed:
                moves=[prescribed["move"]]
            else:
                gid=self.directory.group_for_edge(prescribed["edge"])
                moves=[dict(group=gid,source=self.directory.hosts[gid],target=prescribed["target"])]
        else:
            opening = self.traffic_planning and not self.stats.get("checkpoints", 0)
            if self.step<self.warmup or (not opening and int(self.step-.5)%self.interval):
                return
            self.refresh_active()
            controller_started=perf_counter()
            if not self.traffic_planning:
                costs=self.comm.allgather((self.compute_seconds,self.controller_seconds))
                if not rebalance_worth_checking([row[0] for row in costs],max(row[1] for row in costs),
                                               max(1,512/self.interval)):
                    self.compute_seconds=0.0
                    self.stats['unamortized_checks']=self.stats.get('unamortized_checks',0)+1
                    return
            states=self.comm.gather(self._load_state(),root=0)
            self.compute_seconds=0.0
            if self.rank==0 and self.traffic_planning:
                moves=plan_traffic_moves(self.directory,states,self.group_links,now=self.now(),
                    opening=opening,communication_weight=float(os.environ.get("PARALLEL_SUMO_REGION_COMMUNICATION_WEIGHT","0.25")),
                    short_entries=self.short_entries if self.now() <= self.horizon else None)
            elif self.rank==0:
                moves=plan_region_moves(self.directory,states,max_moves=1,max_fraction=.5,threshold=.15,
                    future_weight=.5,now=self.now(),min_residence=512,group_links=self.group_links,
                    minimum_wall_saving_seconds=max(row[1] for row in costs)/max(1,512/self.interval),
                    communication_weight=float(os.environ.get("PARALLEL_SUMO_REGION_COMMUNICATION_WEIGHT","0.25")))
            else:
                moves=None
            moves=self.comm.bcast(moves,root=0)
        self.stats["checkpoints"]=self.stats.get("checkpoints",0)+1
        for move in moves:
            self.undo=None
            outcome=migrate_region(self,move)
            if self.replaying:
                _assert_same(prescribed["bundle"],outcome.bundle)
                if outcome.committed!=prescribed["committed"]:
                    raise RuntimeError("Migration replay commit result changed")
            field="committed_groups" if outcome.committed else "rollbacks"
            self.stats[field]=self.stats.get(field,0)+1
            self.stats["epoch"]=self.directory.epoch
            if outcome.committed:
                for kind in ("active","future","incoming"):
                    self.stats[f"migrated_{kind}"]=self.stats.get(f"migrated_{kind}",0)+len(outcome.bundle[kind])
            else:
                self.stats["last_error"]=outcome.reason
                self.rejected_until[move["group"]]=self.now()+512
            self.s._observe_region_migration(outcome,self)
        if not (self.replaying or self.schedule):
            measured=perf_counter()-controller_started
            self.controller_seconds=(.8*self.controller_seconds+.2*measured
                                     if self.controller_seconds else measured)
        return bool(moves)

    def after_removal(self, late):
        # Each step begins with a full physical ID read. ACK cleanup and
        # _remove update that same set. A late SUMO notification may belong
        # to an old lifetime. A migration (including rollback) can rebuild IDs.
        if late:
            self.refresh_active()
        if self.checkpoint():
            self.refresh_active()

    def outbound(self,snapshots):
        batches=defaultdict(list)
        blocked={p.lane_id for v,p in self.ledger.outbound_pending.items() if v in self.ledger.source_holds}
        candidates={}
        for snap in snapshots:
            vid=snap.vehicle_id
            self.counts[vid]=snap.route_index
            end=self.ends.get(vid,len(self.routes[vid]))
            if (end==len(self.routes[vid]) or snap.route_index!=end-1
                or snap.lane_id!=self.ledger.boundary_lanes.get(vid) or snap.lane_id in blocked):
                continue
            distance=self.t.lane.getLength(snap.lane_id)-snap.lane_position
            if distance>max(snap.speed*self.ledger.handoff_lookahead_seconds,1):
                continue
            leader=candidates.get(snap.lane_id)
            if leader is None or snap.lane_position>leader.lane_position:
                candidates[snap.lane_id]=snap
        for snap in candidates.values():
            vid=snap.vehicle_id
            # A physical source guard is required until actual target insertion.
            if not self.t.vehicle.getStops(vid,1):
                continue
            leader=self.t.vehicle.getLeader(vid,self.t.lane.getLength(snap.lane_id)-snap.lane_position)
            if leader and leader[0]:
                continue
            index=self.ends[vid]
            target=self.directory.owner(self.routes[vid][index])
            tid=region_transfer_id(vid,index,self.rank,target,self.directory.epoch)
            pending=PendingTransfer(tid,vid,self.rank,target,index,snap.lane_id,snap.lane_position,
                                    snap.speed,self.routes[vid][index:],self.step)
            register_outbound_transfer(self.ledger,pending)
            self.hold_wait.pop(vid,None)
            self.ledger.source_holds.add(vid)
            self.ledger.boundary_lanes.pop(vid,None)
            payload=transfer_payload(pending,self.directory.epoch,
                speed_factor=self.t.vehicle.getSpeedFactor(vid),type_id=self.t.vehicle.getTypeID(vid))
            batches[target].append(payload)
        for vid,options in list(self.teleport_outbound.items()):
            pending=self.ledger.outbound_pending[vid]
            payload=transfer_payload(pending,self.directory.epoch,**options)
            batches[pending.to_rank].append(payload)
            del self.teleport_outbound[vid]
        for vid in sorted(self.virtualize_requests):
            pending=self.ledger.outbound_pending[vid]
            batches[pending.to_rank].append(dict(kind="virtualize",vehicle_id=vid,
                transfer_id=pending.transfer_id,to_rank=pending.to_rank,epoch=self.directory.epoch))
            self.virtualize_requests.discard(vid)
        return batches

    def inbound(self,payloads):
        for payload in payloads:
            if payload.get("kind")=="virtualize":
                vid=payload["vehicle_id"]
                if payload["to_rank"]!=self.rank or payload["epoch"]!=self.directory.epoch:
                    raise RuntimeError(f"Stale virtual insertion control for {vid}")
                inc=self.ledger.awaiting_insertion.get(vid)
                if inc is None:
                    if payload["transfer_id"] in self.ledger.applied_transfers:
                        continue
                    raise RuntimeError(f"Unknown virtual insertion control for {vid}")
                if inc.transfer_id!=payload["transfer_id"]:
                    raise RuntimeError(f"Conflicting virtual insertion control for {vid}")
                if vid in self.virtual_incoming:
                    continue
                row=self._queued_record(vid,"incoming")
                self._remove(vid)
                self._add(vid,inc.transfer_count,factor=row["speed_factor"],type_id=row["type_id"],native_virtual=True)
                self.stats["native_free_queue_upgrades"]=self.stats.get("native_free_queue_upgrades",0)+1
                continue
            inc=self.s._parse_incoming_transfer(payload)
            if inc.to_rank!=self.rank or int(payload["epoch"])!=self.directory.epoch:
                raise RuntimeError(f"Stale or misrouted region transfer {inc.transfer_id}")
            if inc.transfer_id in self.ledger.applied_transfers:
                continue
            if inc.vehicle_id in self.ledger.awaiting_insertion:
                if self.ledger.awaiting_insertion[inc.vehicle_id].transfer_id!=inc.transfer_id:
                    raise RuntimeError("Conflicting queued region transfer")
                continue
            full=self.routes[inc.vehicle_id]
            if (not 0<inc.transfer_count<len(full) or inc.route_segment!=full[inc.transfer_count:]
                or self.directory.owner(full[inc.transfer_count])!=self.rank):
                raise RuntimeError(f"Invalid regional route progress: {inc.transfer_id}")
            self._add(inc.vehicle_id,inc.transfer_count,factor=payload["speed_factor"],type_id=payload["type_id"],
                      native_virtual=bool(payload.get("native_virtual",False)))
            self.ledger.awaiting_insertion[inc.vehicle_id]=inc


def run(simulation,partition_routes,route_info,owners,detailed,rank,comm,row_sink,options):
    ctx=RegionRuntime(simulation,partition_routes,route_info,owners,detailed,rank,comm,options)
    t=ctx.t
    transfer_comm=comm.Dup()
    peers=[r for r in range(comm.size) if r!=rank]
    use_collective=os.environ.get("PARALLEL_SUMO_REGION_EXCHANGE","allgather")=="allgather"
    def exchange(outgoing,tick,phase):
        if use_collective:
            return exchange_region_batches(transfer_comm,rank,outgoing,tick,phase)
        return simulation._exchange_neighbor_batches(transfer_comm,peers,outgoing,tick,phase)
    profile=simulation._new_phase_profile()
    rows=[]
    row_count=0
    tick=0
    while True:
        profile.iterations+=1
        ctx.ledger.rebalance_departed.clear()
        started=perf_counter()
        advance_engine(ctx)
        ctx.step=t.simulation.getTime()-.5
        simulation._profile_add(profile,"step",started)
        started=perf_counter()
        ctx.refresh_active()
        for vid in t.simulation.getDepartedIDList():
            ctx.future.discard(vid)
            ctx.counts[vid]=ctx.base.get(vid,0)
        ack=defaultdict(list)
        inserted=simulation.confirm_incoming_insertions(ctx.ledger,t)
        # confirm_incoming_insertions clears segment offsets for the old segmented
        # runtime. Restore absolute suffix bases for this runtime.
        for inc in inserted:
            ctx.base[inc.vehicle_id]=inc.transfer_count
            ctx.counts[inc.vehicle_id]=inc.transfer_count
            group=ctx.directory.group_for_edge(ctx.routes[inc.vehicle_id][inc.transfer_count])
            ctx.applied_by_group.setdefault(group,set()).add(inc.transfer_id)
            ack[inc.from_rank].append(inc.transfer_id)
        arrived=simulation._consume_rebalance_arrivals(ctx.ledger,tuple(t.simulation.getArrivedIDList()))
        arrived=ctx.recover_teleports(arrived)
        # Validate while the pending ledger still names every held source. An
        # ACK in this tick must not erase evidence of an independently vanished
        # source and turn its synthetic arrival into a terminal trip event.
        simulation._check_source_holds(ctx.ledger,ctx.active,ctx.step)
        simulation._profile_add(profile,"freeze_cleanup",started)
        started=perf_counter()
        ack_ids=exchange(ack,tick,2)
        simulation._profile_add(profile,"sync",started)
        started=perf_counter()
        completed=simulation._drain_acknowledged_transfers(ctx.ledger,ack_ids)
        # Use the existing removal helper before removing IDs from the active
        # cache; it also preserves unrelated natural arrivals flushed by SUMO.
        late=simulation._finalize_completed_transfers(completed,ctx.step,arrived,active_vehicle_ids=ctx.active)
        arrived+=late
        for pending in completed:
            ctx.synthetic_removals[pending.vehicle_id]=ctx.now()+t.simulation.getDeltaT()
            ctx._forget(pending.vehicle_id)
        ctx.recover_boundary_waits()
        simulation._profile_add(profile,"pending_finalize",started)
        started=perf_counter()
        ctx.after_removal(late)
        arrived=simulation._consume_rebalance_arrivals(ctx.ledger,arrived)
        arrived=ctx.filter_arrivals(arrived)
        simulation._profile_add(profile,"rebalance",started)
        started=perf_counter()
        simulation._check_source_holds(ctx.ledger,ctx.active,ctx.step)
        for vid in arrived:
            if vid in ctx.ledger.outbound_pending:
                raise RuntimeError(f"Held regional source arrived before insertion ACK: {vid}")
            ctx.counts[vid]=len(ctx.routes[vid])-1
            ctx._forget(vid)
        owned=ctx.active.difference(ctx.ledger.outbound_pending)
        if row_sink is not None:
            owned=sorted(owned)
        snapshots=simulation._collect_vehicle_snapshots(owned,ledger=ctx.ledger if row_sink is None else None,
            route_offsets=ctx.base,blocked_source_lanes={p.lane_id for v,p in ctx.ledger.outbound_pending.items()
                                                       if v in ctx.ledger.source_holds})
        ctx._arm_guards(snapshots)
        for snap in snapshots:
            ctx.counts[snap.vehicle_id]=snap.route_index
        simulation._observe_region_tick(snapshots,route_info,ctx.counts,ctx.owners,rank,ctx.ledger,ctx.step,arrived,{})
        if row_sink is None:
            row_count+=len(owned)
        else:
            row_count+=simulation._emit_output_rows(snapshots,ctx.ledger,rows,row_sink,rank,ctx.step)
        outbound=ctx.outbound(snapshots)
        simulation._profile_add(profile,"vehicle_loop",started)
        started=perf_counter()
        inbound=exchange(outbound,tick,1)
        simulation._profile_add(profile,"sync",started)
        started=perf_counter()
        ctx.inbound(inbound)
        simulation._profile_add(profile,"inbound",started)
        started=perf_counter()
        finished=False
        if tick%simulation.GLOBAL_TERMINATION_CHECK_INTERVAL==0:
            remaining=t.simulation.getMinExpectedNumber()+len(ctx.ledger.outbound_pending)+len(ctx.ledger.awaiting_insertion)
            finished=comm.allreduce(remaining,op=MPI.SUM)==0
        simulation._profile_add(profile,"sync",started)
        if finished:
            break
        tick+=1
    simulation._flush_rows(rows,row_sink)
    transfer_comm.Free()
    simulation._log_phase_profile(rank,profile,"persistent_regions")
    return row_count
