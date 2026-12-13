from __future__ import annotations

from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import sys

try:
    import tomllib  # type: ignore[attr-defined]
except ModuleNotFoundError:  # pragma: no cover - fallback for Python < 3.11
    try:
        import tomli as tomllib  # type: ignore[no-redef]
    except ModuleNotFoundError:  # pragma: no cover - defer failure until config loading
        tomllib = None  # type: ignore[assignment]


@dataclass
class RouteGenerationConfig:
    enabled: bool = False
    vehicle_count: int = 3600
    depart_gap: float = 0.5
    trip_file_name: str = "trips.trips.xml"
    route_file_name: str = "generated_routes.rou.xml"
    random_trips_script: str | None = None
    trip_attributes: str = 'type="veh_passenger"'


@dataclass
class ProjectConfig:
    name: str
    network_file: Path
    route_file: Path | None
    partitions: int
    session_root: Path
    output_csv: str = "distributed_simulation_res_data.csv"
    mpi_exec: str = "mpiexec"
    python_executable: str = sys.executable
    sumo_binary: str = "sumo"
    route_generation: RouteGenerationConfig | None = None
    config_file: Path | None = None
    partition_load_file: Path | None = None
    mpi_args: list[str] = field(default_factory=list)
    partition_method: str = "corridor"
    partition_seed: int = 42
    enable_rebalance: bool | None = None
    rebalance_interval: int | None = None


def _resolve_path(base_dir: Path, raw_value: str | None) -> Path | None:
    if not raw_value:
        return None
    raw_path = Path(raw_value)
    return raw_path if raw_path.is_absolute() else (base_dir / raw_path).resolve()


def load_config(config_path: str | Path) -> ProjectConfig:
    if tomllib is None:
        raise ModuleNotFoundError(
            "No TOML parser is available. Install `tomli` on Python < 3.11."
        )
    path = Path(config_path).resolve()
    base_dir = path.parent
    data = tomllib.loads(path.read_text(encoding="utf-8"))

    route_generation = None
    if "route_generation" in data:
        route_generation = RouteGenerationConfig(**data["route_generation"])

    config = ProjectConfig(
        name=data["name"],
        network_file=_resolve_path(base_dir, data["network_file"]),
        route_file=_resolve_path(base_dir, data.get("route_file")),
        partitions=int(data["partitions"]),
        session_root=_resolve_path(base_dir, data.get("session_root", "runs")),
        output_csv=data.get("output_csv", "distributed_simulation_res_data.csv"),
        mpi_exec=data.get("mpi_exec", "mpiexec"),
        python_executable=data.get("python_executable", sys.executable),
        sumo_binary=data.get("sumo_binary", "sumo"),
        route_generation=route_generation,
        config_file=path,
        partition_load_file=_resolve_path(base_dir, data.get("partition_load_file")),
        mpi_args=data.get("mpi_args", []),
        partition_method=data.get("partition_method", "corridor"),
        partition_seed=data.get("partition_seed", 42),
        enable_rebalance=data.get("enable_rebalance"),
        rebalance_interval=data.get("rebalance_interval"),
    )
    validate_config(config)
    return config


def validate_output_csv(output_csv: str) -> None:
    path = Path(output_csv)
    if path.anchor or ".." in path.parts:
        raise ValueError("`output_csv` must stay within the session directory.")
    if not output_csv.strip() or not path.parts:
        raise ValueError("`output_csv` must name a file.")
    parts = tuple(os.path.normcase(part.rstrip(" .") if os.name == "nt" else part) for part in path.parts)
    if not all(parts):
        raise ValueError("`output_csv` must name a file within the session directory.")
    if parts[0] in {"session.json", "inputs", "sub_net_files", "logs"} or (
        parts[0] == "outputs"
        and (len(parts) == 1 or parts[1] == "summary.json" or re.fullmatch(r"partition_\d+\.csv", parts[1]))
    ):
        raise ValueError("`output_csv` conflicts with a reserved session path.")


def validate_partition_options(config: ProjectConfig) -> None:
    if config.partition_method not in ("corridor", "kleiden"):
        raise ValueError("partition_method must be 'kleiden' or 'corridor'")
    if type(config.partition_seed) is not int or not 0 <= config.partition_seed < 2**31:
        raise ValueError("partition_seed must be a nonnegative 32-bit signed integer")
    if config.partition_method == "kleiden" and config.partition_load_file is not None:
        raise ValueError("KLeiden uses departure counts and cannot use partition_load_file")
    if config.enable_rebalance is not None and type(config.enable_rebalance) is not bool:
        raise ValueError("enable_rebalance must be a boolean")
    if config.rebalance_interval is not None and (
        type(config.rebalance_interval) is not int or config.rebalance_interval < 1
    ):
        raise ValueError("rebalance_interval must be a positive integer")


def validate_config(config: ProjectConfig) -> None:
    validate_partition_options(config)
    if not config.name.strip():
        raise ValueError("`name` must not be empty.")
    if config.partitions <= 0:
        raise ValueError("`partitions` must be greater than zero.")
    if config.network_file is None:
        raise ValueError("`network_file` is required.")
    if not config.network_file.exists():
        raise FileNotFoundError(f"Network file not found: {config.network_file}")
    if config.session_root is None:
        raise ValueError("`session_root` is required.")
    if config.session_root.exists() and not config.session_root.is_dir():
        raise NotADirectoryError(f"Session root is not a directory: {config.session_root}")
    validate_output_csv(config.output_csv)
    if not config.mpi_exec.strip():
        raise ValueError("`mpi_exec` must not be empty.")
    if not isinstance(config.mpi_args, list) or not all(isinstance(arg, str) and arg.strip() for arg in config.mpi_args):
        raise ValueError("`mpi_args` must be an array of nonempty strings.")
    if not config.python_executable.strip():
        raise ValueError("`python_executable` must not be empty.")
    if not config.sumo_binary.strip():
        raise ValueError("`sumo_binary` must not be empty.")
    if config.route_file is None and not (config.route_generation and config.route_generation.enabled):
        raise ValueError("Provide `route_file` or enable `[route_generation].enabled`.")
    if config.route_file is not None and not config.route_file.exists():
        raise FileNotFoundError(f"Route file not found: {config.route_file}")
    if config.partition_load_file is not None and not config.partition_load_file.is_file():
        raise FileNotFoundError(f"Partition load file not found: {config.partition_load_file}")
    if config.route_generation and config.route_generation.enabled:
        if config.route_generation.vehicle_count <= 0:
            raise ValueError("`route_generation.vehicle_count` must be greater than zero.")
        if config.route_generation.depart_gap <= 0:
            raise ValueError("`route_generation.depart_gap` must be greater than zero.")
        if not config.route_generation.trip_file_name.strip():
            raise ValueError("`route_generation.trip_file_name` must not be empty.")
        if not config.route_generation.route_file_name.strip():
            raise ValueError("`route_generation.route_file_name` must not be empty.")
