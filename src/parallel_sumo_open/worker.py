from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import csv
import faulthandler
import json
import logging
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from mpi4py import MPI
import sumolib

from .routing import decompose_routes, read_route_demand
from .simulation import run_simulation
from .workflow import validate_session_output


logger = logging.getLogger(__name__)
PARTITION_FLUSH_INTERVAL = int(os.environ.get("PARALLEL_SUMO_PARTITION_FLUSH_INTERVAL", "10") or "10")


def configure_logging(session_path: Path, rank: int) -> None:
    log_file = session_path / "logs" / f"worker_{rank}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s - %(levelname)s - %(message)s",
        handlers=[logging.FileHandler(log_file, encoding="utf-8")],
    )


def configure_fault_handler(session_path: Path, rank: int):
    timeout_seconds = int(os.environ.get("PARALLEL_SUMO_FAULTHANDLER_TIMEOUT", "0") or "0")
    if timeout_seconds <= 0:
        return None

    trace_file = session_path / "logs" / f"worker_{rank}.traceback.log"
    trace_handle = trace_file.open("a", encoding="utf-8")
    faulthandler.enable(file=trace_handle)
    faulthandler.dump_traceback_later(timeout_seconds, repeat=True, file=trace_handle)
    return trace_handle


def get_detailed_routes(detailed_route_file: str | Path) -> dict[str, tuple[list[str], str]]:
    vehicles, _ = read_route_demand(detailed_route_file)
    return {vehicle_id: (vehicle.edges, vehicle.depart) for vehicle_id, vehicle in vehicles.items()}


def get_partitions_edges(session_path: str | Path, size: int) -> tuple[dict[int, list[str]], dict[str, int]]:
    session_path = Path(session_path)
    edges_of_partitions: dict[str, int] = {}
    partitions_edges: dict[int, list[str]] = {rank: [] for rank in range(size)}

    for rank in partitions_edges:
        edges_file = session_path / "sub_net_files" / f"partition_{rank}_edges_1.txt"
        lines = edges_file.read_text(encoding="utf-8").splitlines()
        partitions_edges[rank] = [line.strip() for line in lines if line.strip()]
        for edge in partitions_edges[rank]:
            edges_of_partitions[edge] = rank

    return partitions_edges, edges_of_partitions


def get_lane_info(session_path: str | Path, rank: int) -> dict[str, float]:
    network_path = Path(session_path) / "sub_net_files" / f"output_{rank}.net.xml"
    net = sumolib.net.readNet(str(network_path), withInternal=True)
    lane_lengths: dict[str, float] = {}
    for edge in net.getEdges():
        for lane in edge.getLanes():
            lane_lengths[lane.getID()] = lane.getLength()
    return lane_lengths


def correct_route_segs(route_segments: list[list[str]], lane_lengths_dict: dict[str, float]) -> list[list[str]]:
    index = 0
    while index < len(route_segments) - 1:
        segment = route_segments[index]
        if not segment:
            route_segments.pop(index)
            continue
        last_edge = segment[-1]
        lane_id = f"{last_edge}_0"
        lane_length = lane_lengths_dict.get(lane_id, float("inf"))

        if lane_length < 100:
            next_segment = route_segments[index + 1]
            route_segments[index].append(next_segment[0])
            route_segments[index + 1] = next_segment[1:]
            if not route_segments[index + 1]:
                route_segments.pop(index + 1)
        else:
            index += 1
    return route_segments


def merge_adjacent_same_partition_segments(
    route_segments: list[list[str]],
    edges_of_partitions: dict[str, int],
) -> list[list[str]]:
    if not route_segments:
        return []

    merged: list[list[str]] = [list(route_segments[0])]
    for segment in route_segments[1:]:
        if not segment:
            continue
        previous = merged[-1]
        previous_partition = edges_of_partitions.get(previous[0]) if previous else None
        current_partition = edges_of_partitions.get(segment[0])
        if previous_partition is not None and previous_partition == current_partition:
            merged[-1].extend(segment)
        else:
            merged.append(list(segment))
    return merged


def merge_partition_outputs(output_dir: Path, merged_output_path: Path, partitions: int) -> None:
    merged_output_path.parent.mkdir(parents=True, exist_ok=True)
    temp_file = NamedTemporaryFile(
        mode="w", newline="", encoding="utf-8", dir=merged_output_path.parent,
        suffix=".csv.tmp", delete=False,
    )
    temp_path = Path(temp_file.name)
    try:
        with temp_file:
            writer = csv.writer(temp_file)
            writer.writerow(["Time", "Partition_ID", "Vehicle_ID", "X", "Y", "Speed", "Road_ID", "Lane_Index"])
            for rank in range(partitions):
                part_file = output_dir / f"partition_{rank}.csv"
                if not part_file.exists():
                    continue
                with part_file.open("r", newline="", encoding="utf-8") as infile:
                    writer.writerows(csv.reader(infile))
        temp_path.replace(merged_output_path)
    finally:
        temp_path.unlink(missing_ok=True)


def summarize_arrivals(vehicles, reports):
    expected = {(vid, route.edges[-1]) for vid, route in vehicles.items()}
    actual = Counter(pair for report in reports for pair in report["arrivals"])
    return {
        "expected": len(expected),
        "terminal_arrivals": len(expected & actual.keys()),
        "missing": len(expected - actual.keys()),
        "unexpected": len(actual.keys() - expected),
        "duplicates": sum(n - 1 for n in actual.values()),
        "cross_partition_transfers": sum(r["transfers"] for r in reports),
        "rebalance_enabled": reports[0]["rebalance_enabled"],
        "rebalance_checkpoints": reports[0]["checkpoints"],
        "migrated_vehicles": sum(r["migrated"] for r in reports),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Distributed SUMO worker")
    parser.add_argument("--session-path", required=True, help="Prepared session directory")
    parser.add_argument("--detailed-route-file", required=True, help="Detailed vehicle route XML")
    parser.add_argument("--simulation-csv-file", required=True, help="Output CSV path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    comm = MPI.COMM_WORLD
    rank = comm.Get_rank()
    size = comm.Get_size()
    session_path = Path(args.session_path).resolve()
    simulation_csv_file = Path(args.simulation_csv_file).resolve()
    validate_session_output(session_path, simulation_csv_file)

    configure_logging(session_path, rank)
    traceback_handle = configure_fault_handler(session_path, rank)
    output_dir = session_path / "outputs"
    output_dir.mkdir(parents=True, exist_ok=True)
    partition_output_file = output_dir / f"partition_{rank}.csv"

    lane_lengths = get_lane_info(session_path, rank)
    partitions_edges, edges_of_partitions = get_partitions_edges(session_path, size)
    vehicles, vehicle_types = read_route_demand(args.detailed_route_file)
    detailed_routes = {vehicle_id: (vehicle.edges, vehicle.depart) for vehicle_id, vehicle in vehicles.items()}
    vehicle_options = {vehicle_id: vehicle.options for vehicle_id, vehicle in vehicles.items() if vehicle.options}

    sumo_cfg_file = session_path / "sub_net_files" / f"output_{rank}.sumocfg"
    _, vehicle_route_info = decompose_routes(
        {vehicle_id: vehicle.edges for vehicle_id, vehicle in vehicles.items()}, partitions_edges,
    )

    if rank == 0:
        vehicle_route_sets: dict[str, list[list[str]]] = {}
        for vehicle_id in vehicle_route_info:
            route_segments = deepcopy(vehicle_route_info[vehicle_id])
            corrected_segments = correct_route_segs(route_segments, lane_lengths)
            vehicle_route_sets[vehicle_id] = merge_adjacent_same_partition_segments(
                corrected_segments,
                edges_of_partitions,
            )
    else:
        vehicle_route_sets = None

    vehicle_route_sets = comm.bcast(vehicle_route_sets, root=0)
    comm.barrier()
    start_time = MPI.Wtime()
    audit = {} if os.environ.get("PARALLEL_SUMO_VERIFY_ARRIVALS") == "1" else None
    benchmark = os.environ.get("PARALLEL_SUMO_COMPARE") == "1"

    with partition_output_file.open("w", newline="", encoding="utf-8") as partition_file:
        partition_writer = csv.writer(partition_file)
        flush_batches = 0

        def write_rows(rows: list[list[object]]) -> None:
            nonlocal flush_batches
            partition_writer.writerows(rows)
            flush_batches += 1
            if flush_batches >= PARTITION_FLUSH_INTERVAL:
                partition_file.flush()
                flush_batches = 0

        row_count = run_simulation(
            vehicle_route_sets,
            vehicle_route_sets,
            edges_of_partitions,
            str(sumo_cfg_file),
            detailed_routes,
            rank,
            comm,
            row_sink=None if benchmark else write_rows,
            vehicle_options=vehicle_options,
            vehicle_types=vehicle_types,
            **({"audit": audit} if audit is not None else {}),
        )
        partition_file.flush()

    elapsed_time = MPI.Wtime() - start_time
    logger.info("Process %s finished in %.6f seconds with %s rows", rank, elapsed_time, row_count)

    comm.barrier()
    if audit is not None:
        reports = comm.gather(audit, root=0)
        summary = summarize_arrivals(vehicles, reports) if rank == 0 else None
        summary = comm.bcast(summary, root=0)
        if rank == 0:
            if benchmark:
                starts = {}
                ends = {}
                for report in reports:
                    for vid, tick in report["departures"].items():
                        starts[vid] = min(tick, starts.get(vid, tick))
                    ends.update(report["terminal_times"])
                times = {vid: [starts[vid], tick] for vid, tick in ends.items() if vid in starts}
                (output_dir / "trip-times.json").write_text(json.dumps(times), encoding="utf-8")
                summary.update(core_seconds=max(r["core_seconds"] for r in reports),
                               steps=max(r["steps"] for r in reports))
            (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
            print(json.dumps(summary), flush=True)
        if summary["missing"] or summary["unexpected"] or summary["duplicates"]:
            raise RuntimeError(f"Terminal arrival check failed: {summary}")
    if rank == 0 and not benchmark:
        merge_partition_outputs(output_dir, simulation_csv_file, size)

    if traceback_handle is not None:
        faulthandler.cancel_dump_traceback_later()
        traceback_handle.close()


if __name__ == "__main__":
    main()
