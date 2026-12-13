import csv
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET

import pytest

from parallel_sumo_open.config import ProjectConfig
from parallel_sumo_open.workflow import prepare_session


def _run_and_count_arrivals(
    metadata, mode, *, block_entry_seconds=0, skip_boundary_probe=False, trace_boundary=False,
    no_trajectory=False,
    rebalance=False, fail_rebalance_prepare=False,
):
    if shutil.which(metadata.mpi_exec) is None:
        pytest.skip("MPI launcher is required")
    env = os.environ.copy()
    src = Path(__file__).resolve().parents[1] / "src"
    env["PYTHONPATH"] = str(src) + os.pathsep + env.get("PYTHONPATH", "")
    env["PARALLEL_SUMO_RUNTIME_MODE"] = mode
    env["PARALLEL_SUMO_ENABLE_REBALANCE"] = "1" if rebalance else "0"
    if rebalance:
        env.update(PARALLEL_SUMO_REBALANCE_WARMUP_STEPS="8", PARALLEL_SUMO_REBALANCE_GAP_STEPS="32",
                   PARALLEL_SUMO_REBALANCE_THRESHOLD="0.01", PARALLEL_SUMO_REBALANCE_CHECK_INTERVAL="8",
                   PARALLEL_SUMO_REBALANCE_MAX_FRACTION="0.5")
    env["PARALLEL_SUMO_TEST_REBALANCE_FAIL_PREPARE"] = "1" if fail_rebalance_prepare else "0"
    env["PARALLEL_SUMO_TEST_REBALANCE_COUNTS_ONLY"] = "1" if rebalance else "0"
    env["PARALLEL_SUMO_SUMO_BINARY"] = metadata.sumo_binary
    env["PARALLEL_SUMO_TEST_BLOCK_ENTRY"] = str(block_entry_seconds)
    env["PARALLEL_SUMO_TEST_TRACE_BOUNDARY"] = "1" if trace_boundary else "0"
    env["PARALLEL_SUMO_TEST_NO_TRAJECTORY"] = "1" if no_trajectory else "0"
    env["PARALLEL_SUMO_TEST_SKIP_BOUNDARY_PROBE"] = "1" if skip_boundary_probe else "0"
    subprocess.run(
        [
            metadata.mpi_exec, "-n", str(metadata.partitions),
            sys.executable, "-m", "mpi4py", str(Path(__file__).resolve()),
            "--session-path", str(metadata.session_dir),
            "--detailed-route-file", str(metadata.route_file),
            "--simulation-csv-file", str(metadata.output_csv_path),
        ],
        cwd=metadata.session_dir, env=env, check=True, timeout=60,
    )
    return sorted(
        tuple(arrival)
        for path in metadata.session_dir.glob("arrivals_*.json")
        for arrival in json.loads(path.read_text())
    )


def _corridor_session(tmp_path, first_edge, length, route_xml=None, partitions=2):
    if shutil.which("netconvert") is None:
        pytest.skip("netconvert is required")
    nodes = tmp_path / "corridor.nod.xml"
    edges = tmp_path / "corridor.edg.xml"
    net = tmp_path / "corridor.net.xml"
    routes = tmp_path / "corridor.rou.xml"
    nodes.write_text(
        f'<nodes><node id="a" x="0" y="0"/><node id="b" x="{length}" y="0"/>'
        f'<node id="c" x="{length + 200}" y="0"/></nodes>'
    )
    edges.write_text(
        f'<edges><edge id="{first_edge}" from="a" to="b" speed="30"/>'
        '<edge id="last" from="b" to="c" speed="30"/></edges>'
    )
    subprocess.run(
        ["netconvert", "-n", str(nodes), "-e", str(edges), "-o", str(net)],
        capture_output=True, check=True,
    )
    routes.write_text(
        route_xml or
        f'<routes><vehicle id="v" depart="0"><route edges="{first_edge} last"/></vehicle></routes>'
    )
    metadata = prepare_session(ProjectConfig("corridor", net, routes, partitions, tmp_path / "runs"))
    if partitions == 2:
        subnet_dir = metadata.session_dir / "sub_net_files"
        (subnet_dir / "partition_0_edges_1.txt").write_text(first_edge + "\n")
        (subnet_dir / "partition_1_edges_1.txt").write_text("last\n")
    return metadata


@pytest.mark.parametrize("mode", ["reference_legacy", "staged_ack", "neighbor_sync"])
def test_arrival_after_skipping_transfer_window(tmp_path, mode):
    metadata = _corridor_session(tmp_path, "first", 108)
    assert _run_and_count_arrivals(metadata, mode, skip_boundary_probe=True) == [
        ("v", "first"), ("v", "last"),
    ]


def test_underscore_edge_is_preserved_during_transfer(tmp_path):
    metadata = _corridor_session(tmp_path, "first_leg", 120)
    arrivals = _run_and_count_arrivals(metadata, "reference_legacy")
    with metadata.output_csv_path.open(newline="") as handle:
        edges = {row["Road_ID"] for row in csv.DictReader(handle)}
    assert "first_leg" in edges
    assert ("v", "last") in arrivals


@pytest.mark.parametrize("mode", ["reference_legacy", "staged_ack", "neighbor_sync"])
@pytest.mark.parametrize("block_seconds", [45, 335])
@pytest.mark.parametrize("no_trajectory", [False, True])
def test_blocked_entry_keeps_upstream_leader_until_destination_departure(tmp_path, mode, block_seconds, no_trajectory):
    metadata = _corridor_session(
        tmp_path, "first", 120,
        '<routes>'
        '<vehicle id="blocker" depart="0"><route edges="last"/></vehicle>'
        '<vehicle id="lead" depart="0"><route edges="first last"/></vehicle>'
        '<vehicle id="follower" depart="3"><route edges="first last"/></vehicle>'
        '</routes>',
    )
    arrivals = _run_and_count_arrivals(metadata, mode, block_entry_seconds=block_seconds,
                                      no_trajectory=no_trajectory)
    source = json.loads((metadata.session_dir / "blocked_entry_0.json").read_text())
    target = json.loads((metadata.session_dir / "blocked_entry_1.json").read_text())
    inserted_at = target["lead_departures"][0]

    assert inserted_at >= block_seconds
    assert ("lead", "last") in arrivals and ("follower", "last") in arrivals
    assert source["lead_present"][-1] >= inserted_at
    assert target["follower_departures"][0] >= inserted_at
    assert not source["collisions"] and not target["collisions"]
    assert any(tick < inserted_at and lead_present and speed < 0.1
               for tick, lead_present, speed in source["follower"])


@pytest.mark.parametrize("mode", ["reference_legacy", "staged_ack", "neighbor_sync"])
@pytest.mark.parametrize("no_trajectory", [False, True])
def test_open_boundary_hands_off_moving_vehicle(tmp_path, mode, no_trajectory):
    metadata = _corridor_session(
        tmp_path, "first", 300,
        '<routes><vType id="steady" sigma="0" speedFactor="1"/>'
        '<vehicle id="lead" type="steady" depart="0"><route edges="first last"/></vehicle></routes>',
    )

    assert ("lead", "last") in _run_and_count_arrivals(
        metadata, mode, trace_boundary=True, no_trajectory=no_trajectory,
    )
    source = json.loads((metadata.session_dir / "blocked_entry_0.json").read_text())
    target = json.loads((metadata.session_dir / "blocked_entry_1.json").read_text())
    assert source["lead_present"][-1] >= target["lead_departures"][0]
    moving = [speed for _, speed in source["lead_speeds"][1:]]
    assert moving and min(moving) > 0.1, source["lead_speeds"]
    assert target["lead_speeds"][0][1] > 0.1


def test_last_boundary_transfer_retains_source_until_actual_insertion(tmp_path):
    metadata = _corridor_session(
        tmp_path, "first", 120,
        '<routes><vehicle id="blocker" depart="0"><route edges="last"/></vehicle>'
        '<vehicle id="lead" depart="0"><route edges="first last"/></vehicle></routes>',
    )
    assert ("lead", "last") in _run_and_count_arrivals(
        metadata, "neighbor_sync", block_entry_seconds=335, no_trajectory=True,
    )
    source = json.loads((metadata.session_dir / "blocked_entry_0.json").read_text())
    target = json.loads((metadata.session_dir / "blocked_entry_1.json").read_text())
    assert target["lead_departures"][0] >= 335
    assert source["lead_present"][-1] >= target["lead_departures"][0]
    assert not source["collisions"] and not target["collisions"]


def test_confirmed_leader_releases_the_lane_before_planning_the_follower(tmp_path):
    from parallel_sumo_open import simulation

    metadata = _corridor_session(
        tmp_path, "first", 300,
        '<routes><vType id="steady" sigma="0" speedFactor="1"/>'
        '<vehicle id="lead" type="steady" depart="0" departPos="100" departSpeed="20">'
        '<route edges="first last"/></vehicle>'
        '<vehicle id="follower" type="steady" depart="0" departPos="70" departSpeed="20">'
        '<route edges="first last"/></vehicle></routes>',
    )
    native = {}
    traci = simulation.traci
    traci.start(["sumo", "-n", str(metadata.network_file), "-r", str(metadata.route_file), "--no-warnings"])
    try:
        while traci.simulation.getMinExpectedNumber():
            traci.simulationStep()
            for vid in traci.vehicle.getIDList():
                if vid not in native and traci.vehicle.getRoadID(vid) == "last":
                    native[vid] = traci.simulation.getTime()
    finally:
        traci.close()
    arrivals = _run_and_count_arrivals(metadata, "neighbor_sync", trace_boundary=True, no_trajectory=True)
    target = json.loads((metadata.session_dir / "blocked_entry_1.json").read_text())
    assert ("lead", "last") in arrivals and ("follower", "last") in arrivals
    gap = target["follower_departures"][0] - target["lead_departures"][0]
    assert gap <= native["follower"] - native["lead"] + 1
    assert not target["collisions"]


@pytest.mark.parametrize("mode", ["reference_legacy", "staged_ack", "neighbor_sync"])
def test_transfer_can_depart_close_to_a_yield_junction(tmp_path, mode):
    if shutil.which("netconvert") is None:
        pytest.skip("netconvert is required")
    nodes = tmp_path / "entry.nod.xml"
    edges = tmp_path / "entry.edg.xml"
    net = tmp_path / "entry.net.xml"
    routes = tmp_path / "entry.rou.xml"
    nodes.write_text(
        '<nodes><node id="a" x="-124" y="0"/><node id="b" x="-4" y="0"/>'
        '<node id="j" x="0" y="0" type="priority"/><node id="c" x="200" y="0"/>'
        '<node id="d" x="0" y="-100"/><node id="e" x="0" y="100"/></nodes>'
    )
    edges.write_text(
        '<edges><edge id="first" from="a" to="b" speed="30" priority="1"/>'
        '<edge id="short" from="b" to="j" speed="30" priority="1"/>'
        '<edge id="last" from="j" to="c" speed="30" priority="1"/>'
        '<edge id="priority_in" from="d" to="j" speed="30" priority="3"/>'
        '<edge id="priority_out" from="j" to="e" speed="30" priority="3"/></edges>'
    )
    subprocess.run(
        ["netconvert", "-n", str(nodes), "-e", str(edges), "-o", str(net)],
        capture_output=True, check=True,
    )
    routes.write_text(
        '<routes><vehicle id="v" depart="0"><route edges="first short last"/></vehicle></routes>'
    )
    metadata = prepare_session(ProjectConfig("entry", net, routes, 2, tmp_path / "runs"))
    subnet = metadata.session_dir / "sub_net_files"
    (subnet / "partition_0_edges_1.txt").write_text("first\npriority_in\npriority_out\n")
    (subnet / "partition_1_edges_1.txt").write_text("short\nlast\n")

    assert ("v", "last") in _run_and_count_arrivals(metadata, mode)


@pytest.mark.parametrize("mode", ["reference_legacy", "staged_ack", "neighbor_sync"])
def test_boundary_stop_uses_last_occurrence_of_edge(tmp_path, mode):
    if shutil.which("netconvert") is None:
        pytest.skip("netconvert is required")
    nodes = tmp_path / "ring.nod.xml"
    edges = tmp_path / "ring.edg.xml"
    net = tmp_path / "ring.net.xml"
    routes = tmp_path / "ring.rou.xml"
    nodes.write_text(
        '<nodes><node id="a" x="0" y="0"/><node id="b" x="120" y="0"/>'
        '<node id="c" x="120" y="120"/><node id="d" x="0" y="120"/>'
        '<node id="e" x="240" y="0"/></nodes>'
    )
    edges.write_text(
        '<edges><edge id="ab" from="a" to="b"/><edge id="bc" from="b" to="c"/>'
        '<edge id="cd" from="c" to="d"/><edge id="da" from="d" to="a"/>'
        '<edge id="be" from="b" to="e"/></edges>'
    )
    subprocess.run(
        ["netconvert", "-n", str(nodes), "-e", str(edges), "-o", str(net)],
        capture_output=True, check=True,
    )
    routes.write_text(
        '<routes><vehicle id="v" depart="0"><route edges="ab bc cd da ab be"/></vehicle></routes>'
    )
    metadata = prepare_session(ProjectConfig("ring", net, routes, 2, tmp_path / "runs"))
    subnet = metadata.session_dir / "sub_net_files"
    (subnet / "partition_0_edges_1.txt").write_text("ab\nbc\ncd\nda\n")
    (subnet / "partition_1_edges_1.txt").write_text("be\n")

    assert ("v", "be") in _run_and_count_arrivals(metadata, mode)
    with metadata.output_csv_path.open(newline="") as handle:
        assert {row["Road_ID"] for row in csv.DictReader(handle)} >= {"ab", "bc", "cd", "da", "be"}


@pytest.mark.parametrize("mode", ["reference_legacy", "staged_ack", "neighbor_sync"])
def test_explicit_departure_near_boundary_keeps_its_speed(tmp_path, mode):
    metadata = _corridor_session(
        tmp_path, "first", 120,
        '<routes><vehicle id="v" depart="0" departPos="105" departSpeed="20">'
        '<route edges="first last"/></vehicle></routes>',
    )

    assert ("v", "last") in _run_and_count_arrivals(metadata, mode)
    with metadata.output_csv_path.open(newline="") as handle:
        first = next(row for row in csv.DictReader(handle) if row["Road_ID"] == "first")
    assert float(first["X"]) == pytest.approx(105.0)
    assert float(first["Speed"]) == pytest.approx(20.0)


def test_named_route_vehicle_is_simulated(tmp_path):
    metadata = _corridor_session(
        tmp_path, "first", 120,
        '<routes><route id="shared" edges="first last"/>'
        '<vehicle id="v" route="shared" depart="0"/></routes>',
    )
    assert ("v", "last") in _run_and_count_arrivals(metadata, "reference_legacy")


def test_previously_generated_passenger_type_is_supported(tmp_path):
    metadata = _corridor_session(
        tmp_path, "first", 120,
        '<routes><vehicle id="v" depart="0" type="veh_passenger">'
        '<route edges="first last"/></vehicle></routes>',
        partitions=1,
    )
    assert ("v", "last") in _run_and_count_arrivals(metadata, "reference_legacy")


@pytest.mark.parametrize("mode", ["reference_legacy", "staged_ack", "neighbor_sync"])
def test_vehicle_type_survives_transfer_and_departure_options_are_used(tmp_path, mode):
    metadata = _corridor_session(
        tmp_path, "first", 120,
        '<routes><vType id="slow" maxSpeed="2" sigma="0"/>'
        '<vehicle id="v" type="slow" depart="0" departPos="50" departSpeed="2">'
        '<route edges="first last"/></vehicle></routes>',
    )
    assert ("v", "last") in _run_and_count_arrivals(metadata, mode)
    with metadata.output_csv_path.open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    first = next(row for row in rows if row["Road_ID"] == "first")
    assert float(first["X"]) == pytest.approx(50.0)
    assert float(first["Speed"]) == pytest.approx(2.0)
    assert {row["Road_ID"] for row in rows} >= {"first", "last"}
    assert max(float(row["Speed"]) for row in rows) <= 2.0


def test_prepare_rejects_more_partitions_than_nodes(tmp_path):
    with pytest.raises(ValueError, match="4 partitions.*3 nodes"):
        _corridor_session(tmp_path, "first", 120, partitions=4)
    assert not list((tmp_path / "runs").glob("*/session.json"))


@pytest.mark.parametrize("mode", ["reference_legacy", "staged_ack", "neighbor_sync"])
@pytest.mark.parametrize("no_trajectory", [False, True])
def test_albany_200_vehicles_reach_their_final_edge(tmp_path, mode, no_trajectory):
    network = os.environ.get("PARALLEL_SUMO_TEST_ALBANY_NET")
    if not network:
        pytest.skip("set PARALLEL_SUMO_TEST_ALBANY_NET to the Albany network path")
    routes = Path(__file__).resolve().parents[1] / "benchmarks" / "routes_200.rou.xml"
    expected = sorted(
        (vehicle.attrib["id"], vehicle.find("route").attrib["edges"].split()[-1])
        for vehicle in ET.parse(routes).getroot().findall("vehicle")
    )
    metadata = prepare_session(ProjectConfig("albany_200", Path(network), routes, 2, tmp_path))
    arrivals = _run_and_count_arrivals(metadata, mode, no_trajectory=no_trajectory)
    final_edge = dict(expected)
    assert len(expected) == 200
    assert [(vid, edge) for vid, edge in arrivals if edge == final_edge[vid]] == expected


@pytest.mark.parametrize("no_trajectory", [False, True])
@pytest.mark.parametrize("fail_prepare", [False, True])
@pytest.mark.parametrize("mode", ["neighbor_sync", "reference_legacy", "staged_ack"])
@pytest.mark.parametrize("guarded_target", [False, True])
def test_dynamic_road_migration_keeps_pose_progress_and_all_final_arrivals(tmp_path, no_trajectory, fail_prepare, mode, guarded_target):
    if shutil.which("netconvert") is None:
        pytest.skip("netconvert is required")
    nodes, edges, routes = ET.Element("nodes"), ET.Element("edges"), ET.Element("routes")
    ET.SubElement(nodes, "node", id="hub", x="0", y="300")
    ET.SubElement(nodes, "node", id="end", x="1000", y="300")
    ET.SubElement(edges, "edge", id="exit", **{"from":"hub", "to":"end", "speed":"20"})
    ET.SubElement(routes, "vType", id="steady", sigma="0", speedFactor="1")
    source_edges = []
    for branch in range(4):
        ET.SubElement(nodes, "node", id=f"start{branch}", x="-2100", y=str(200*branch))
        ET.SubElement(nodes, "node", id=f"mid{branch}", x="-2000", y=str(200*branch))
        for edge, a, b in ((f"prefix{branch}", f"start{branch}", f"mid{branch}"),
                           (f"branch{branch}", f"mid{branch}", "hub")):
            ET.SubElement(edges, "edge", id=edge, **{"from":a, "to":b, "speed":"20"})
            source_edges.append(edge)
        for index in range(2):
            vehicle = ET.SubElement(routes, "vehicle", id=f"car{branch}_{index}", type="steady",
                                    depart="0", departPos=str(75-25*index), departSpeed="10")
            ET.SubElement(vehicle, "route", edges=f"prefix{branch} branch{branch} exit")
    for name, root in (("nodes.xml", nodes), ("edges.xml", edges), ("demand.xml", routes)):
        ET.ElementTree(root).write(tmp_path / name)
    net = tmp_path / "net.xml"
    subprocess.run(["netconvert", "-n", str(tmp_path / "nodes.xml"), "-e", str(tmp_path / "edges.xml"),
                    "-o", str(net)], check=True, capture_output=True)
    if guarded_target:
        for index in range(10):
            vehicle = ET.SubElement(routes, "vehicle", id=f"blocker{index}", type="steady",
                                    depart="0", departPos=str(80+20*index), departSpeed="10")
            ET.SubElement(vehicle, "route", edges="exit")
        ET.ElementTree(routes).write(tmp_path / "demand.xml")
    metadata = prepare_session(ProjectConfig("dynamic", net, tmp_path / "demand.xml", 3 if guarded_target else 2, tmp_path / "runs"))
    subnet = metadata.session_dir / "sub_net_files"
    (subnet / "partition_0_edges_1.txt").write_text("\n".join(source_edges) + "\n")
    (subnet / "partition_1_edges_1.txt").write_text("exit\n")
    if guarded_target:
        (subnet / "partition_2_edges_1.txt").write_text("")
    arrivals = _run_and_count_arrivals(metadata, mode, no_trajectory=no_trajectory,
                                      rebalance=True, fail_rebalance_prepare=fail_prepare)
    expected = [(f"car{branch}_{index}", "exit") for branch in range(4) for index in range(2)]
    if guarded_target:
        expected += [(f"blocker{index}", "exit") for index in range(10)]
    assert [item for item in arrivals if item[1] == "exit"] == sorted(expected)
    audits = [json.loads((metadata.session_dir / f"rebalance-{rank}.json").read_text()) for rank in range(metadata.partitions)]
    assert sum(audit["stats"].get("sent", 0) for audit in audits) > 0
    assert sum(audit["stats"].get("sent", 0) for audit in audits) == sum(audit["stats"].get("received", 0) for audit in audits)
    assert any(audit["offset_seen"] >= 1 for audit in audits)
    assert all(before == after for audit in audits for before,after in audit["times"])
    if guarded_target:
        assert audits[2]["stats"].get("received", 0) > 0
    if fail_prepare:
        assert any(audit["stats"].get("rollbacks", 0) > 0 for audit in audits)


@pytest.mark.parametrize("no_trajectory", [False, True])
def test_albany_200_with_actual_dynamic_migrations(tmp_path, no_trajectory):
    network = os.environ.get("PARALLEL_SUMO_TEST_ALBANY_NET")
    if not network:
        pytest.skip("set PARALLEL_SUMO_TEST_ALBANY_NET to the Albany network path")
    routes = Path(__file__).resolve().parents[1] / "benchmarks/routes_200.rou.xml"
    expected = {vehicle.attrib["id"]: vehicle.find("route").attrib["edges"].split()[-1]
                for vehicle in ET.parse(routes).getroot().findall("vehicle")}
    metadata = prepare_session(ProjectConfig("albany_dynamic", Path(network), routes, 2, tmp_path / "runs"))
    arrivals = _run_and_count_arrivals(metadata, "neighbor_sync", rebalance=True, no_trajectory=no_trajectory)
    assert [(vid, edge) for vid, edge in arrivals if edge == expected[vid]] == sorted(expected.items())
    audits = [json.loads((metadata.session_dir / f"rebalance-{rank}.json").read_text()) for rank in range(2)]
    assert sum(audit["stats"].get("sent", 0) for audit in audits) > 0


if __name__ == "__main__":
    from mpi4py import MPI
    from parallel_sumo_open import simulation, worker

    # Record SUMO arrival events together with the local route on which the vehicle departed.
    traci = simulation.traci
    refresh_active = simulation._refresh_active_vehicle_ids

    def checked_active_cache(active):
        refresh_active(active)
        assert active == set(traci.vehicle.getIDList()), (active, traci.vehicle.getIDList())

    simulation._refresh_active_vehicle_ids = checked_active_cache
    step = traci.simulationStep
    destinations = {}
    arrivals = []
    rebalance_stats = {}
    rebalance_times = []
    offset_seen = 0
    rebalance = simulation.sumo_snapshot_v3

    def record_rebalance(*args, **kwargs):
        global rebalance_stats, offset_seen
        ledger = args[6]
        before = traci.simulation.getTime()
        received_before = ledger.rebalance_stats.get("received", 0)
        if os.environ.get("PARALLEL_SUMO_TEST_REBALANCE_COUNTS_ONLY") == "1":
            kwargs["compute_seconds"] = None
        result = rebalance(*args, **kwargs)
        rebalance_times.append((before, traci.simulation.getTime()))
        rebalance_stats = dict(ledger.rebalance_stats)
        offset_seen = max(offset_seen, max(ledger.segment_route_offsets.values(), default=0))
        if ledger.rebalance_stats.get("received", 0) > received_before:
            active = set(traci.vehicle.getIDList())
            for vid in traci.simulation.getDepartedIDList():
                if vid in active:
                    destinations[vid] = traci.vehicle.getRoute(vid)[-1]
        return result

    simulation.sumo_snapshot_v3 = record_rebalance
    if os.environ.get("PARALLEL_SUMO_TEST_REBALANCE_FAIL_PREPARE") == "1" and MPI.COMM_WORLD.rank == 1:
        from parallel_sumo_open import dynamic
        prepare = dynamic._safe_add_rebalanced_vehicle
        failed_once = False

        def fail_first_prepare(*args, **kwargs):
            global failed_once
            prepare(*args, **kwargs)
            if not failed_once:
                failed_once = True
                raise RuntimeError("injected real-SUMO rebalance prepare failure")

        dynamic._safe_add_rebalanced_vehicle = fail_first_prepare
    block_seconds = int(os.environ.get("PARALLEL_SUMO_TEST_BLOCK_ENTRY", "0"))
    trace_boundary = block_seconds or os.environ.get("PARALLEL_SUMO_TEST_TRACE_BOUNDARY") == "1"
    entry_trace = {
        "lead_departures": [], "lead_present": [], "lead_speeds": [], "follower": [],
        "follower_departures": [], "collisions": [],
    }

    def record_step():
        step()
        departed = traci.simulation.getDepartedIDList()
        for vehicle_id in departed:
            destinations[vehicle_id] = traci.vehicle.getRoute(vehicle_id)[-1]
        if trace_boundary:
            tick = traci.simulation.getTime()
            if "blocker" in departed:
                traci.vehicle.setStop("blocker", "last", pos=0.1, laneIndex=0, duration=block_seconds)
            if "lead" in departed:
                entry_trace["lead_departures"].append(tick)
            if "follower" in departed:
                entry_trace["follower_departures"].append(tick)
            entry_trace["collisions"].extend(traci.simulation.getCollidingVehiclesIDList())
            active = traci.vehicle.getIDList()
            if "lead" in active:
                entry_trace["lead_present"].append(tick)
                entry_trace["lead_speeds"].append((tick, traci.vehicle.getSpeed("lead")))
            if "follower" in active:
                entry_trace["follower"].append((tick, "lead" in active, traci.vehicle.getSpeed("follower")))
        for vehicle_id in traci.simulation.getArrivedIDList():
            arrivals.append((vehicle_id, destinations.pop(vehicle_id)))

    traci.simulationStep = record_step
    if os.environ.get("PARALLEL_SUMO_TEST_NO_TRAJECTORY") == "1":
        original_run = worker.run_simulation

        def run_without_trajectory(*args, **kwargs):
            kwargs["row_sink"] = None
            return original_run(*args, **kwargs)

        worker.run_simulation = run_without_trajectory
    if os.environ.get("PARALLEL_SUMO_TEST_SKIP_BOUNDARY_PROBE") == "1":
        simulation._ready_for_segment_transfer = lambda *args: False
        noop = lambda *args, **kwargs: None
        simulation._boundary_stop_scheduler = lambda *args: (noop, noop)
    worker.main()
    Path(f"arrivals_{MPI.COMM_WORLD.rank}.json").write_text(json.dumps(arrivals))
    Path(f"rebalance-{MPI.COMM_WORLD.rank}.json").write_text(json.dumps(
        dict(stats=rebalance_stats, times=rebalance_times, offset_seen=offset_seen)))
    if trace_boundary:
        Path(f"blocked_entry_{MPI.COMM_WORLD.rank}.json").write_text(json.dumps(entry_trace))
