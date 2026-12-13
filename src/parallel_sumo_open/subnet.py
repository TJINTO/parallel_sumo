from __future__ import annotations

from pathlib import Path
import json
import shutil
import xml.etree.ElementTree as ET

from .partitioning import partition, _write_partition_neighbors


def get_edge_xml_file(nodes: list[str], root: ET.Element) -> tuple[list[str], list[str], list[str]]:
    partition_edges_1: list[str] = []
    partition_edges_2: list[str] = []
    boundary_nodes: list[str] = []

    for edge_obj_xml in root.findall("edge"):
        edge_id = edge_obj_xml.get("id")
        from_node = edge_obj_xml.get("from")
        to_node = edge_obj_xml.get("to")
        if edge_id is None or from_node is None or to_node is None:
            continue

        if from_node in nodes and to_node in nodes:
            partition_edges_1.append(edge_id)
            partition_edges_2.append(edge_id)
        elif from_node in nodes and to_node not in nodes:
            boundary_nodes.append(to_node)
            partition_edges_1.append(edge_id)
            partition_edges_2.append(edge_id)
        elif from_node not in nodes and to_node in nodes:
            partition_edges_2.append(edge_id)

    return partition_edges_1, partition_edges_2, boundary_nodes


def write_edges_to_file(edges: list[str], filename: str | Path) -> None:
    path = Path(filename)
    path.write_text("".join(f"{edge}\n" for edge in edges), encoding="utf-8")


def create_subnet_files_v2(output_prefix: str | Path, step_length: float = 1.0) -> Path:
    output_prefix = Path(output_prefix)
    net_file = output_prefix.with_suffix(".net.xml")
    cfg_file = output_prefix.with_suffix(".sumocfg")

    cfg_file.write_text(
        f"""<configuration>
    <input>
        <net-file value="{net_file.name}"/>
    </input>
    <time>
        <step-length value="{step_length}" />
    </time>
    <processing>
        <ignore-route-errors value="true"/>
        <tls.actuated.show-detectors value="t"/>
    </processing>
    <gui_only>
        <delay value="50"/>
        <gui-settings-file value="map.view.xml"/>
    </gui_only>
</configuration>""",
        encoding="utf-8",
    )
    return cfg_file


def create_v2(
    base_path: str | Path, net_file: str | Path, rou_file: str | Path, size: int,
    *, edge_workloads: dict[str, float] | None = None,
    partition_method: str = "corridor", partition_seed: int = 42,
) -> None:
    base_path = Path(base_path)
    net_file = Path(net_file)
    rou_file = Path(rou_file)
    sub_net_dir = base_path / "sub_net_files"
    sub_net_dir.mkdir(parents=True, exist_ok=True)
    if partition_method == "kleiden":
        from .kleiden import partition_network

        graph, partitions = partition_network(net_file, rou_file, size, seed=partition_seed)
        _write_partition_neighbors(rou_file, graph, partitions)
        report = {
            "method": partition_method, "seed": partition_seed, "nodes": partitions,
            "departures": {p: sum(graph.nodes[n]["weight"] for n in nodes)
                           for p, nodes in partitions.items()},
        }
        (sub_net_dir / "partition.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    elif partition_method == "corridor":
        partitions = partition(str(net_file), str(rou_file), size, edge_workloads=edge_workloads,
                               seed=partition_seed)
    else:
        raise ValueError(f"Unknown partition method {partition_method!r}")

    tree = ET.parse(net_file)
    root = tree.getroot()

    for rank, partition_nodes in partitions.items():
        output_prefix = sub_net_dir / f"output_{rank}"
        partition_edges_1, partition_edges_2, _ = get_edge_xml_file(partition_nodes, root)

        write_edges_to_file(partition_edges_1, sub_net_dir / f"partition_{rank}_edges_1.txt")
        write_edges_to_file(partition_edges_2, sub_net_dir / f"partition_{rank}_edges.txt")

        shutil.copy2(net_file, output_prefix.with_suffix(".net.xml"))
        create_subnet_files_v2(output_prefix)
