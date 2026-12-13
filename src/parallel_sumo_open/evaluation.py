"""Paired core timing and trip checks for the KLeiden examples."""
from __future__ import annotations

import json
from pathlib import Path
from statistics import mean, median
from time import perf_counter
import xml.etree.ElementTree as ET

from .routing import read_route_demand
from .workflow import prepare_session, run_session


def trip_metrics(native, parallel):
    if not native or native.keys() != parallel.keys():
        raise ValueError("Both runs must contain the same nonempty set of vehicle IDs")
    n = [native[v][1] - native[v][0] for v in native]
    p = [parallel[v][1] - parallel[v][0] for v in native]
    if min(n) < 0 or min(p) < 0:
        raise ValueError("Found a trip ending before departure")
    return dict(pairs=len(n), native_mean_trip_seconds=mean(n),
                parallel_mean_trip_seconds=mean(p), mean_trip_bias_seconds=mean(p) - mean(n),
                trip_mae_seconds=mean(abs(a - b) for a, b in zip(n, p)))


def _native(session):
    import libsumo as engine
    from .dynamic import init_simulation

    vehicles, types = read_route_demand(session.route_file)
    demand = {v: (row.edges, row.depart) for v, row in vehicles.items()}
    owners = {edges[0]: 0 for edges, _ in demand.values()}
    segments = {v: [edges] for v, (edges, _) in demand.items()}
    options = {v: row.options for v, row in vehicles.items()}
    cfg = session.session_dir / "sub_net_files/output_0.sumocfg"
    command = [session.sumo_binary, "-c", str(cfg), "--no-warnings"]
    if types:
        path = session.session_dir / "outputs/native-types.add.xml"
        root = ET.Element("additional")
        root.extend(types)
        ET.ElementTree(root).write(path, encoding="utf-8", xml_declaration=True)
        command.extend(["--additional-files", str(path)])
    starts, destinations, times = {}, {}, {}
    steps = 0
    engine.start(command)
    try:
        init_simulation(demand, owners, 0, segments, options)
        started = perf_counter()
        while engine.simulation.getMinExpectedNumber():
            engine.simulationStep()
            steps += 1
            now = engine.simulation.getTime()
            for vid in engine.simulation.getDepartedIDList():
                starts[vid] = now
                destinations[vid] = engine.vehicle.getRoute(vid)[-1]
            for vid in engine.simulation.getArrivedIDList():
                if vid in times or destinations[vid] != vehicles[vid].edges[-1]:
                    raise ValueError(f"Invalid native arrival for {vid!r}")
                times[vid] = [starts[vid], now]
        seconds = perf_counter() - started
    finally:
        engine.close()
    if times.keys() != vehicles.keys():
        raise ValueError("Native SUMO did not finish the full demand")
    return seconds, steps, times


def compare(config, session_name, repetitions) -> Path:
    if config.partition_method != "kleiden" or repetitions < 1:
        raise ValueError("compare requires partition_method='kleiden' and positive repetitions")
    session = prepare_session(config, session_name)
    output = session.session_dir / "outputs"
    records = []
    for i in range(repetitions):
        if i % 2:
            run_session(session, benchmark=True)
        native_time, native_steps, native = _native(session)
        if not i % 2:
            run_session(session, benchmark=True)
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        parallel = json.loads((output / "trip-times.json").read_text(encoding="utf-8"))
        metrics = trip_metrics(native, parallel)
        records.append(dict(native_core_seconds=native_time, native_steps=native_steps,
                            parallel_core_seconds=summary["core_seconds"], parallel=summary, **metrics))
        (output / f"trips-{i}.json").write_text(
            json.dumps(dict(native=native, parallel=parallel)), encoding="utf-8")
    serial = median(row["native_core_seconds"] for row in records)
    distributed = median(row["parallel_core_seconds"] for row in records)
    report = dict(repetitions=records, ranks=session.partitions, partition_seed=session.partition_seed,
                  loading_included=False, trajectory_output=False, online_rebalancing_included=True,
                  native_median_seconds=serial, parallel_median_seconds=distributed,
                  speedup=serial / distributed)
    path = output / "comparison.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return path
