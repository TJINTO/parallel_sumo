import os

import pytest

from parallel_sumo_open.worker import merge_adjacent_same_partition_segments, merge_partition_outputs


def test_merge_adjacent_same_partition_segments_collapses_self_transfer_boundary() -> None:
    route_segments = [
        ["edge_a", "edge_b"],
        ["edge_c", "edge_d"],
        ["edge_e"],
    ]
    edges_of_partitions = {
        "edge_a": 1,
        "edge_b": 1,
        "edge_c": 1,
        "edge_d": 1,
        "edge_e": 0,
    }

    merged = merge_adjacent_same_partition_segments(route_segments, edges_of_partitions)

    assert merged == [["edge_a", "edge_b", "edge_c", "edge_d"], ["edge_e"]]


def test_merge_adjacent_same_partition_segments_keeps_real_partition_boundary() -> None:
    route_segments = [
        ["edge_a"],
        ["edge_b"],
        ["edge_c"],
    ]
    edges_of_partitions = {
        "edge_a": 0,
        "edge_b": 1,
        "edge_c": 0,
    }

    merged = merge_adjacent_same_partition_segments(route_segments, edges_of_partitions)

    assert merged == route_segments


def test_merge_does_not_truncate_file_linked_to_output(tmp_path):
    session = tmp_path / "session.json"
    session.write_text('{"partitions": 1}', encoding="utf-8")
    output = tmp_path / "result.csv"
    try:
        os.link(session, output)
    except OSError as exc:
        pytest.skip(f"hard links unavailable: {exc}")
    (tmp_path / "partition_0.csv").write_text("1,0,v,0,0,0,e,0\n", encoding="utf-8")

    merge_partition_outputs(tmp_path, output, 1)

    assert session.read_text(encoding="utf-8") == '{"partitions": 1}'
    assert output.read_text(encoding="utf-8").endswith("1,0,v,0,0,0,e,0\n")
