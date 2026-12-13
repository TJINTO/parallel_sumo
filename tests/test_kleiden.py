"""The reference pipeline must not silently run the later partitioner."""
from dataclasses import replace
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys

import networkx as nx
import pytest

from parallel_sumo_open.config import load_config, validate_config
from parallel_sumo_open.workflow import prepare_session, SessionMetadata, run_session

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def test_merge_smallest_adjacent_communities_instead_of_distant_nodes():
    from parallel_sumo_open.kleiden import merge_to_k
    graph = nx.path_graph(list("abcdefg"))
    groups = {0: ["a"], 1: ["b","c","d"], 2: ["e","f"], 3: ["g"]}
    merged = merge_to_k(graph, groups, 3)
    assert list(merged.values()) == [["e","f"], ["g"], list("abcd")]
    assert groups[0] == ["a"]


def test_disconnected_components_must_not_be_merged_to_hit_k():
    from parallel_sumo_open.kleiden import merge_to_k
    graph = nx.Graph([("a","b"), ("c","d")])
    with pytest.raises(ValueError, match="connected"):
        merge_to_k(graph, {0: ["a","b"], 1: ["c","d"]}, 1)


def test_annealing_moves_weighted_boundary_and_preserves_connectivity():
    from parallel_sumo_open.kleiden import adjust_boundaries
    graph = nx.path_graph(list("abcdef"))
    nx.set_node_attributes(graph, dict(a=20,b=5,c=20,d=1,e=1,f=1), "weight")
    groups = {0: list("abc"), 1: list("def")}
    result = adjust_boundaries(graph, groups, seed=42)
    assert set(result[0]) == {"a","b"}
    assert set(result[1]) == set("cdef")
    assert groups[0] == list("abc")


def test_short_edges_never_empty_a_partition():
    from parallel_sumo_open.kleiden import adjust_short_edges
    graph = nx.path_graph(list("abc"))
    result = adjust_short_edges(graph, {0:["a"], 1:["b"], 2:["c"]},
                                {"ab":("a","b",2.),"bc":("b","c",1.)})
    assert result == {0:["a"], 1:["b"], 2:["c"]}


def test_v3_uses_rank_order_and_respects_conflicts_and_budget():
    from parallel_sumo_open.dynamic import _plan_count_groups
    states = [
        dict(active_count=n, occupied=set(), loaded=set(), blocked=set(), groups=[])
        for n in [12, 4, 2]
    ]
    states[0]["groups"] = [dict(road=road, vehicles=[dict(vehicle_id=road)])
                           for road in "abcd"]
    states[1]["occupied"].add("a")
    states[2]["loaded"].add("a")
    result = _plan_count_groups(states, fraction=.25)
    assert [(m["road"],m["source"],m["target"]) for m in result] == [
        ("b",0,1), ("c",0,1), ("d",0,2)]
    assert states[1]["occupied"] == {"a"}


def test_arrival_audit_rejects_duplicates_wrong_destinations_and_unknown_ids():
    from types import SimpleNamespace
    from parallel_sumo_open.worker import summarize_arrivals
    vehicles = {vid:SimpleNamespace(edges=["start","end"]) for vid in ("a","b","c")}
    result = summarize_arrivals(vehicles, [dict(
        arrivals=[("a","end"),("a","end"),("b","start"),("x","end")],
        checkpoints=3, migrated=1, transfers=2, rebalance_enabled=True)])
    assert result["missing"] == 2 and result["unexpected"] == 2
    assert result["duplicates"] == result["terminal_arrivals"] == 1


@pytest.mark.parametrize("k", [1, 2, 5, 12])
def test_reference_partition_has_exact_count_reproducibility_and_coverage(k):
    from parallel_sumo_open.kleiden import partition_network
    config = load_config(EXAMPLES / "minimal.toml")
    before = random.getstate()
    graph, groups = partition_network(config.network_file, config.route_file, k, seed=42)
    assert random.getstate() == before
    assert groups == partition_network(config.network_file, config.route_file, k, seed=42)[1]
    assert set(groups) == set(range(k))
    assert all(nodes and nx.is_connected(graph.subgraph(nodes)) for nodes in groups.values())
    assert sorted(x for nodes in groups.values() for x in nodes) == sorted(graph)
    assert sum(nx.get_node_attributes(graph, "weight").values()) == 40
    assert graph.nodes["A0"]["weight"] == graph.nodes["F1"]["weight"] == 20


def test_reference_config_and_session_preserve_methods_and_cache(tmp_path, monkeypatch):
    config = replace(load_config(EXAMPLES / "dynamic.toml"), session_root=tmp_path)
    assert config.partition_method == "kleiden"
    assert config.enable_rebalance
    a = prepare_session(config, "a")
    b = prepare_session(replace(config, enable_rebalance=False), "b")
    c = prepare_session(replace(config, partition_seed=999), "c")
    prepare_session(replace(config, partition_method="corridor"), "d")
    assert len(list((tmp_path / ".prepare_cache").iterdir())) == 3
    assert (a.session_dir / "inputs/partitions_neighbors.json").read_bytes() == (
        b.session_dir / "inputs/partitions_neighbors.json").read_bytes()
    for meta in (a,b,c):
        report = json.loads((meta.session_dir / "sub_net_files/partition.json").read_text())
        assert report["method"] == "kleiden" and report["seed"] == meta.partition_seed
        assert len(report["nodes"]) == 2
        assert sum(report["departures"].values()) == 40
    captured = []
    monkeypatch.setattr(subprocess, "run", lambda cmd, **kw: captured.append(kw["env"]))
    for meta in (a,b):
        restored = SessionMetadata.from_file(meta.session_dir)
        assert restored.partition_method == "kleiden"
        run_session(restored)
    assert [e["PARALLEL_SUMO_ENABLE_REBALANCE"] for e in captured] == ["1","0"]
    assert captured[0]["PARALLEL_SUMO_REBALANCE_CHECK_INTERVAL"] == "32"
    assert captured[0]["PARALLEL_SUMO_REBALANCE_METRIC"] == "active_count"


@pytest.mark.parametrize("patch", [
    dict(partition_method="typo"), dict(partition_seed=-1), dict(rebalance_interval=0),
    dict(enable_rebalance="false"), dict(partition_load_file=Path(__file__)),
])
def test_invalid_reference_options_fail_before_preparation(patch):
    with pytest.raises(ValueError):
        validate_config(replace(load_config(EXAMPLES/"dynamic.toml"), **patch))


@pytest.mark.parametrize("name", ["minimal", "dynamic"])
def test_paper_example_real_mpi(tmp_path, name):
    if not shutil.which("mpiexec"):
        pytest.skip("MPI launcher required")
    shutil.copytree(EXAMPLES / "data", tmp_path / "data")
    config = tmp_path / (name + ".toml")
    shutil.copy2(EXAMPLES / config.name, config)
    subprocess.run([sys.executable, "-m", "parallel_sumo_open", "pipeline",
                    "--config", str(config), "--session-name", name], check=True, timeout=75,
                   cwd=Path(__file__).resolve().parents[1], env=_python_env())
    report = json.loads((tmp_path/"runs"/name/"outputs/summary.json").read_text())
    assert report["terminal_arrivals"] == report["expected"] == 40
    assert report["missing"] == report["unexpected"] == report["duplicates"] == 0
    assert report["cross_partition_transfers"] > 0
    assert report["rebalance_enabled"] == (name == "dynamic")
    if name == "dynamic":
        assert report["rebalance_checkpoints"] > 0
        assert report["migrated_vehicles"] > 0


def _python_env():
    import os
    env = {k:v for k,v in os.environ.items() if not k.startswith("PARALLEL_SUMO_")}
    env["PYTHONPATH"] = str(EXAMPLES.parent / "src")
    return env


def test_comparison_uses_actual_trip_durations_and_catches_missing_data():
    from parallel_sumo_open.evaluation import trip_metrics
    native = {"a": [1, 11], "b": [3, 13]}
    simulated = {"a": [5, 13], "b": [9, 21]}
    metrics = trip_metrics(native, simulated)
    assert metrics["trip_mae_seconds"] == 2
    assert metrics["mean_trip_bias_seconds"] == 0
    with pytest.raises(ValueError):
        trip_metrics(native, {"a": [1, 11]})


def test_reference_compare_runs_without_trajectory_io(tmp_path):
    if not shutil.which("mpiexec"):
        pytest.skip("MPI launcher required")
    shutil.copytree(EXAMPLES / "data", tmp_path / "data")
    config = tmp_path / "dynamic.toml"
    shutil.copy2(EXAMPLES / config.name, config)
    subprocess.run([sys.executable, "-m", "parallel_sumo_open", "compare",
                    "--config", str(config), "--session-name", "comparison", "--repetitions", "1"],
                   check=True, timeout=75, cwd=tmp_path, env=_python_env())
    root = tmp_path / "runs/comparison"
    report = json.loads((root / "outputs/comparison.json").read_text())
    assert report["repetitions"][0]["pairs"] == 40
    assert report["speedup"] > 0
    assert not (root / "distributed_simulation_res_data.csv").exists()
    assert all(f.stat().st_size == 0 for f in (root / "outputs").glob("partition_*.csv"))
