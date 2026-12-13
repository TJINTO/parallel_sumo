from dataclasses import replace
from pathlib import Path
import json

import pytest

from parallel_sumo_open.config import ProjectConfig
from parallel_sumo_open.workflow import SessionMetadata, prepare_session
from parallel_sumo_open import workflow


def test_measured_partition_loads_reach_preparation_and_invalidate_cache(tmp_path, monkeypatch):
    network = tmp_path / "net.xml"
    route = tmp_path / "routes.xml"
    loads = tmp_path / "loads.json"
    network.write_text("<net/>")
    route.write_text("<routes/>")
    loads.write_text('{"edge": 10}')
    received = []

    def create(session_dir, net, route, partitions, *, edge_workloads):
        received.append(edge_workloads)
        _write_test_subnets(session_dir, partitions)

    monkeypatch.setattr(workflow, "_create_subnets", create)
    config = ProjectConfig("profiled", network, route, 2, tmp_path / "runs",
                           partition_load_file=loads)
    first = prepare_session(config, "first")
    prepare_session(config, "cached")
    loads.write_text('{"edge": 30}')
    second = prepare_session(config, "changed")

    assert received == [{"edge": 10}, {"edge": 30}]
    assert json.loads((first.session_dir / "inputs" / "partition-loads.json").read_text()) == {"edge": 10}
    assert json.loads((second.session_dir / "inputs" / "partition-loads.json").read_text()) == {"edge": 30}


def _write_test_subnets(session_dir, partitions):
    sub_net_dir = session_dir / "sub_net_files"
    for rank in range(partitions):
        (sub_net_dir / f"output_{rank}.net.xml").write_text("<net/>", encoding="utf-8")
        (sub_net_dir / f"output_{rank}.sumocfg").write_text("<configuration/>", encoding="utf-8")
        (sub_net_dir / f"partition_{rank}_edges_1.txt").write_text("edge_a\n", encoding="utf-8")


def test_mpi_placement_arguments_survive_preparation_and_reach_the_launcher(tmp_path, monkeypatch):
    network = tmp_path / "net.xml"
    route = tmp_path / "routes.xml"
    network.write_text("<net/>")
    route.write_text("<routes/>")
    monkeypatch.setattr(workflow, "_create_subnets",
                        lambda directory, net, routes, ranks: _write_test_subnets(directory, ranks))
    config = ProjectConfig("pcores", network, route, 8, tmp_path / "runs",
                           mpi_args=["-affinity_layout", "seq:p"])
    prepared = prepare_session(config, "pcores")
    metadata = SessionMetadata.from_file(prepared.session_dir)
    captured = []
    monkeypatch.setattr(workflow.subprocess, "run", lambda command, **kwargs: captured.append(command))
    workflow.run_session(metadata)
    assert captured[0][:5] == ["mpiexec", "-affinity_layout", "seq:p", "-n", "8"]
    raw = json.loads(metadata.metadata_file.read_text())
    del raw["mpi_args"]
    metadata.metadata_file.write_text(json.dumps(raw))
    assert SessionMetadata.from_file(prepared.session_dir).mpi_args == []


def test_prepare_session_creates_metadata_and_materializes_inputs(tmp_path: Path, monkeypatch) -> None:
    network = tmp_path / "network.net.xml"
    route = tmp_path / "routes.rou.xml"
    network.write_text("<net/>", encoding="utf-8")
    route.write_text("<routes/>", encoding="utf-8")

    captured: dict[str, object] = {}

    def fake_create_subnets(session_dir: Path, net_file: Path, route_file: Path, partitions: int) -> None:
        captured["base_path"] = str(session_dir)
        captured["net_file"] = str(net_file)
        captured["rou_file"] = str(route_file)
        captured["size"] = partitions
        _write_test_subnets(session_dir, partitions)

    monkeypatch.setattr(workflow, "_create_subnets", fake_create_subnets)

    config = ProjectConfig(
        name="demo",
        network_file=network,
        route_file=route,
        partitions=3,
        session_root=tmp_path / "runs",
        config_file=tmp_path / "config.toml",
    )

    metadata = prepare_session(config, session_name="demo-session")

    assert metadata.session_dir.exists()
    assert (metadata.session_dir / "sub_net_files" / "map.view.xml").exists()
    assert (metadata.session_dir / "outputs").exists()
    assert metadata.metadata_file.exists()
    assert captured["size"] == 3
    assert Path(captured["net_file"]).exists()
    assert Path(captured["rou_file"]).exists()

    loaded = SessionMetadata.from_file(metadata.session_dir)
    assert loaded.schema_version == 1
    assert loaded.session_dir == metadata.session_dir
    assert loaded.network_file == metadata.network_file


def test_prepare_session_rejects_existing_session_directory(tmp_path: Path, monkeypatch) -> None:
    network = tmp_path / "network.net.xml"
    route = tmp_path / "routes.rou.xml"
    network.write_text("<net/>", encoding="utf-8")
    route.write_text("<routes/>", encoding="utf-8")

    monkeypatch.setattr(
        workflow, "_create_subnets",
        lambda session_dir, net, route, partitions: _write_test_subnets(session_dir, partitions),
    )

    config = ProjectConfig(
        name="demo",
        network_file=network,
        route_file=route,
        partitions=2,
        session_root=tmp_path / "runs",
        config_file=tmp_path / "config.toml",
    )

    prepare_session(config, session_name="duplicate")

    try:
        prepare_session(config, session_name="duplicate")
    except FileExistsError:
        pass
    else:
        raise AssertionError("Expected FileExistsError for duplicate session directory.")


def test_prepare_session_cleans_up_failed_session(tmp_path: Path, monkeypatch) -> None:
    network = tmp_path / "network.net.xml"
    route = tmp_path / "routes.rou.xml"
    network.write_text("<net/>", encoding="utf-8")
    route.write_text("<routes/>", encoding="utf-8")

    def fail_create_subnets(*args, **kwargs) -> None:
        raise RuntimeError("subnet generation failed")

    monkeypatch.setattr(workflow, "_create_subnets", fail_create_subnets)

    config = ProjectConfig(
        name="demo",
        network_file=network,
        route_file=route,
        partitions=2,
        session_root=tmp_path / "runs",
        config_file=tmp_path / "config.toml",
    )

    try:
        prepare_session(config, session_name="broken-session")
    except RuntimeError:
        pass
    else:
        raise AssertionError("Expected RuntimeError when subnet creation fails.")

    assert not (tmp_path / "runs" / "broken-session").exists()


def test_prepare_session_reuses_cached_subnets_for_identical_inputs(tmp_path: Path, monkeypatch) -> None:
    network = tmp_path / "network.net.xml"
    route = tmp_path / "routes.rou.xml"
    network.write_text("<net/>", encoding="utf-8")
    route.write_text("<routes/>", encoding="utf-8")

    call_count = {"value": 0}

    def fake_create_subnets(session_dir: Path, net_file: Path, route_file: Path, partitions: int) -> None:
        call_count["value"] += 1
        _write_test_subnets(session_dir, partitions)

    monkeypatch.setattr(workflow, "_create_subnets", fake_create_subnets)

    config = ProjectConfig(
        name="demo",
        network_file=network,
        route_file=route,
        partitions=2,
        session_root=tmp_path / "runs",
        config_file=tmp_path / "config.toml",
    )

    first = prepare_session(config, session_name="cached-first")
    second = prepare_session(config, session_name="cached-second")

    assert call_count["value"] == 1
    assert (first.session_dir / "sub_net_files" / "output_0.sumocfg").exists()
    assert (second.session_dir / "sub_net_files" / "output_0.sumocfg").exists()
    assert (second.session_dir / "sub_net_files" / "partition_0_edges_1.txt").read_text(encoding="utf-8") == "edge_a\n"


@pytest.mark.parametrize(
    "target",
    ["session.json", "outputs/partition_0.csv", "inputs/routes.rou.xml", "sub_net_files/output_0.sumocfg"],
)
def test_run_rejects_output_collisions_before_launch(tmp_path, monkeypatch, target):
    metadata = SessionMetadata(
        1, tmp_path, tmp_path / "inputs" / "network.net.xml",
        tmp_path / "inputs" / "routes.rou.xml", 2, "result.csv",
        "mpiexec", "python", "sumo", None, "",
    )
    monkeypatch.setattr(workflow.subprocess, "run", lambda *a, **kw: pytest.fail("launched MPI"))
    with pytest.raises(ValueError, match="output_csv"):
        workflow.run_session(replace(metadata, output_csv=target))


def test_prepare_does_not_publish_incomplete_partition_assets(tmp_path, monkeypatch):
    network = tmp_path / "network.net.xml"
    route = tmp_path / "routes.rou.xml"
    network.write_text("<net/>", encoding="utf-8")
    route.write_text("<routes/>", encoding="utf-8")
    monkeypatch.setattr(
        workflow, "_create_subnets",
        lambda session_dir, net, route, partitions: _write_test_subnets(session_dir, 1),
    )
    config = ProjectConfig("demo", network, route, 2, tmp_path / "runs")
    with pytest.raises(ValueError, match="output_1.sumocfg"):
        prepare_session(config, session_name="incomplete")
    assert not (config.session_root / "incomplete" / "session.json").exists()
