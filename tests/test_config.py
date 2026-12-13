from pathlib import Path
import os

import pytest

from parallel_sumo_open.config import load_config, validate_output_csv


def test_load_config_resolves_relative_paths(tmp_path: Path) -> None:
    network = tmp_path / "network.net.xml"
    route = tmp_path / "routes.rou.xml"
    config_path = tmp_path / "config.toml"

    network.write_text("<net/>", encoding="utf-8")
    route.write_text("<routes/>", encoding="utf-8")
    config_path.write_text(
        "\n".join(
            [
                'name = "demo"',
                'network_file = "network.net.xml"',
                'route_file = "routes.rou.xml"',
                "partitions = 4",
                'session_root = "runs"',
                'mpi_args = ["-affinity_layout", "seq:p"]',
            ]
        ),
        encoding="utf-8",
    )

    config = load_config(config_path)

    assert config.network_file == network.resolve()
    assert config.route_file == route.resolve()
    assert config.session_root == (tmp_path / "runs").resolve()
    assert config.mpi_args == ["-affinity_layout", "seq:p"]


def test_load_config_rejects_output_path_escaping_session(tmp_path: Path) -> None:
    network = tmp_path / "network.net.xml"
    route = tmp_path / "routes.rou.xml"
    config_path = tmp_path / "config.toml"

    network.write_text("<net/>", encoding="utf-8")
    route.write_text("<routes/>", encoding="utf-8")
    config_path.write_text(
        "\n".join(
            [
                'name = "demo"',
                'network_file = "network.net.xml"',
                'route_file = "routes.rou.xml"',
                "partitions = 2",
                'output_csv = "../escape.csv"',
            ]
        ),
        encoding="utf-8",
    )

    try:
        load_config(config_path)
    except ValueError as exc:
        assert "output_csv" in str(exc)
    else:
        raise AssertionError("Expected ValueError for invalid output_csv path.")


@pytest.mark.skipif(os.name != "nt", reason="Win32 strips trailing dots and spaces")
@pytest.mark.parametrize("path", ["outputs/partition_0.csv.", "outputs/partition_0.csv ", "session.json."])
def test_windows_output_alias_cannot_overwrite_reserved_file(path):
    with pytest.raises(ValueError, match="output_csv"):
        validate_output_csv(path)
