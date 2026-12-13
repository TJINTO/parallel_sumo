from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import os
from importlib import resources

from .config import ProjectConfig, validate_output_csv, validate_partition_options

PREPARE_CACHE_SCHEMA_VERSION = "v10"


@dataclass
class SessionMetadata:
    schema_version: int
    session_dir: Path
    network_file: Path
    route_file: Path
    partitions: int
    output_csv: str
    mpi_exec: str
    python_executable: str
    sumo_binary: str
    config_file: Path | None
    created_at: str
    mpi_args: list[str] = field(default_factory=list)
    partition_method: str = "corridor"
    partition_seed: int = 42
    enable_rebalance: bool | None = None
    rebalance_interval: int | None = None

    @property
    def metadata_file(self) -> Path:
        return self.session_dir / "session.json"

    @property
    def output_csv_path(self) -> Path:
        return self.session_dir / self.output_csv

    def to_dict(self) -> dict[str, object]:
        return {
            "schema_version": self.schema_version,
            "session_dir": str(self.session_dir),
            "network_file": str(self.network_file),
            "route_file": str(self.route_file),
            "partitions": self.partitions,
            "partition_method": self.partition_method,
            "partition_seed": self.partition_seed,
            "enable_rebalance": self.enable_rebalance,
            "rebalance_interval": self.rebalance_interval,
            "output_csv": self.output_csv,
            "mpi_exec": self.mpi_exec,
            "mpi_args": self.mpi_args,
            "python_executable": self.python_executable,
            "sumo_binary": self.sumo_binary,
            "config_file": str(self.config_file) if self.config_file else None,
            "created_at": self.created_at,
        }

    @classmethod
    def from_file(cls, session_dir: str | Path) -> "SessionMetadata":
        metadata_path = Path(session_dir) / "session.json"
        data = json.loads(metadata_path.read_text(encoding="utf-8"))
        return cls(
            schema_version=int(data.get("schema_version", 1)),
            session_dir=Path(data["session_dir"]).resolve(),
            network_file=Path(data["network_file"]).resolve(),
            route_file=Path(data["route_file"]).resolve(),
            partitions=int(data["partitions"]),
            output_csv=data["output_csv"],
            mpi_exec=data["mpi_exec"],
            python_executable=data["python_executable"],
            sumo_binary=data["sumo_binary"],
            config_file=Path(data["config_file"]).resolve() if data.get("config_file") else None,
            created_at=data["created_at"],
            mpi_args=data.get("mpi_args", []),
            partition_method=data.get("partition_method", "corridor"),
            partition_seed=data.get("partition_seed", 42),
            enable_rebalance=data.get("enable_rebalance"),
            rebalance_interval=data.get("rebalance_interval"),
        )

    def save(self) -> None:
        self.metadata_file.write_text(
            json.dumps(self.to_dict(), indent=2, ensure_ascii=False),
            encoding="utf-8",
        )


def _default_session_name(project_name: str) -> str:
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"{project_name}_{timestamp}"


def _create_subnets(
    session_dir: Path, network_file: Path, route_file: Path, partitions: int,
    *, edge_workloads: dict[str, float] | None = None,
    partition_method: str = "corridor", partition_seed: int = 42,
) -> None:
    from . import subnet

    subnet.create_v2(str(session_dir), str(network_file), str(route_file), partitions,
                    edge_workloads=edge_workloads, partition_method=partition_method,
                    partition_seed=partition_seed)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _prepare_cache_dir(
    session_root: Path,
    network_file: Path,
    route_file: Path,
    partitions: int,
    partition_load_file: Path | None = None,
    partition_method: str = "corridor", partition_seed: int = 42,
) -> Path:
    profile_hash = _hash_file(partition_load_file) if partition_load_file else ""
    cache_key = hashlib.sha256(
        (
            f"{PREPARE_CACHE_SCHEMA_VERSION}:{partition_method}:{partition_seed}:"
            f"{_hash_file(network_file)}:{_hash_file(route_file)}:{partitions}:{profile_hash}"
        ).encode("utf-8")
    ).hexdigest()
    return session_root / ".prepare_cache" / cache_key


def _copy_tree_contents(source_dir: Path, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    for source_path in source_dir.iterdir():
        target_path = target_dir / source_path.name
        if source_path.is_dir():
            shutil.copytree(source_path, target_path, dirs_exist_ok=True)
        else:
            shutil.copy2(source_path, target_path)


def _missing_subnet_files(directory: Path, partitions: int) -> list[str]:
    names = (
        name
        for rank in range(partitions)
        for name in (f"output_{rank}.sumocfg", f"output_{rank}.net.xml", f"partition_{rank}_edges_1.txt")
    )
    return [name for name in names if not (directory / name).is_file()]


def _restore_cached_subnets(cache_dir: Path, session_dir: Path, partitions: int) -> bool:
    if _missing_subnet_files(cache_dir, partitions):
        return False
    _copy_tree_contents(cache_dir, session_dir / "sub_net_files")
    return True


def _store_cached_subnets(session_dir: Path, cache_dir: Path) -> None:
    if cache_dir.exists():
        return

    cache_dir.parent.mkdir(parents=True, exist_ok=True)
    temp_cache_dir = cache_dir.with_name(f"{cache_dir.name}.tmp")
    shutil.rmtree(temp_cache_dir, ignore_errors=True)
    shutil.copytree(session_dir / "sub_net_files", temp_cache_dir)
    temp_cache_dir.replace(cache_dir)


def _copy_map_view(target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    resource = resources.files("parallel_sumo_open").joinpath("map.view.xml")
    with resources.as_file(resource) as resource_path:
        shutil.copy2(resource_path, target_dir / "map.view.xml")


def create_session_dir(config: ProjectConfig, session_name: str | None = None) -> Path:
    name = session_name or _default_session_name(config.name)
    session_dir = config.session_root / name
    if session_dir.exists():
        raise FileExistsError(f"Session directory already exists: {session_dir}")
    (session_dir / "sub_net_files").mkdir(parents=True, exist_ok=False)
    (session_dir / "inputs").mkdir(parents=True, exist_ok=True)
    (session_dir / "logs").mkdir(parents=True, exist_ok=True)
    (session_dir / "outputs").mkdir(parents=True, exist_ok=True)
    _copy_map_view(session_dir / "sub_net_files")
    return session_dir.resolve()


def _find_random_trips_script(config: ProjectConfig) -> Path:
    if config.route_generation and config.route_generation.random_trips_script:
        path = Path(config.route_generation.random_trips_script)
        if path.is_absolute():
            return path
        if config.config_file is not None:
            return (config.config_file.parent / path).resolve()
        return path.resolve()

    sumo_home = os.environ.get("SUMO_HOME")
    if not sumo_home:
        raise RuntimeError(
            "Route generation requested but SUMO_HOME is not set and no randomTrips.py path was provided."
        )
    candidate = Path(sumo_home) / "tools" / "randomTrips.py"
    if not candidate.exists():
        raise FileNotFoundError(f"randomTrips.py not found at {candidate}")
    return candidate


def _materialize_inputs(config: ProjectConfig, session_dir: Path) -> tuple[Path, Path]:
    inputs_dir = session_dir / "inputs"
    network_copy = inputs_dir / config.network_file.name
    shutil.copy2(config.network_file, network_copy)

    if config.route_file is not None:
        route_copy = inputs_dir / config.route_file.name
        shutil.copy2(config.route_file, route_copy)
        return network_copy, route_copy

    if not config.route_generation or not config.route_generation.enabled:
        raise ValueError("Route generation is not enabled and no route file was provided.")

    trip_file = inputs_dir / config.route_generation.trip_file_name
    route_file = inputs_dir / config.route_generation.route_file_name
    random_trips_script = _find_random_trips_script(config)
    end_time = int(config.route_generation.vehicle_count * config.route_generation.depart_gap)

    command = [
        config.python_executable,
        str(random_trips_script),
        "-n",
        str(network_copy),
        "-r",
        str(route_file),
        "-o",
        str(trip_file),
        "-p",
        str(config.route_generation.depart_gap),
        "--validate",
        "-e",
        str(end_time),
        "--trip-attributes",
        config.route_generation.trip_attributes,
    ]
    subprocess.run(command, check=True)
    return network_copy, route_file


def prepare_session(config: ProjectConfig, session_name: str | None = None) -> SessionMetadata:
    validate_partition_options(config)
    validate_output_csv(config.output_csv)
    session_dir = create_session_dir(config, session_name=session_name)
    try:
        network_file, route_file = _materialize_inputs(config, session_dir)
        edge_workloads = None
        profile_copy = None
        if config.partition_load_file is not None:
            profile_copy = session_dir / "inputs" / "partition-loads.json"
            if profile_copy.exists():
                raise ValueError("Partition load filename conflicts with the network or demand input")
            shutil.copy2(config.partition_load_file, profile_copy)
            edge_workloads = json.loads(profile_copy.read_text(encoding="utf-8"))
            if not isinstance(edge_workloads, dict):
                raise ValueError("Partition loads must map edge IDs to vehicle-seconds")
        cache_dir = _prepare_cache_dir(config.session_root, network_file, route_file,
                                       config.partitions, profile_copy, config.partition_method,
                                       config.partition_seed)
        if not _restore_cached_subnets(cache_dir, session_dir, config.partitions):
            options = {"edge_workloads": edge_workloads} if edge_workloads is not None else {}
            if config.partition_method != "corridor" or config.partition_seed != 42:
                options.update(partition_method=config.partition_method, partition_seed=config.partition_seed)
            _create_subnets(session_dir, network_file, route_file, config.partitions, **options)
            _validate_subnet_files(session_dir, config.partitions)
            neighbors = route_file.with_name("partitions_neighbors.json")
            if neighbors.is_file():
                shutil.copy2(neighbors, session_dir / "sub_net_files" / neighbors.name)
            _store_cached_subnets(session_dir, cache_dir)
        else:
            neighbors = session_dir / "sub_net_files" / "partitions_neighbors.json"
            if neighbors.is_file():
                shutil.copy2(neighbors, route_file.with_name(neighbors.name))

        metadata = SessionMetadata(
            schema_version=1,
            session_dir=session_dir,
            network_file=network_file,
            route_file=route_file,
            partitions=config.partitions,
            output_csv=config.output_csv,
            mpi_exec=config.mpi_exec,
            python_executable=config.python_executable,
            sumo_binary=config.sumo_binary,
            config_file=config.config_file,
            created_at=datetime.now(timezone.utc).isoformat(),
            mpi_args=list(config.mpi_args),
            partition_method=config.partition_method,
            partition_seed=config.partition_seed,
            enable_rebalance=config.enable_rebalance,
            rebalance_interval=config.rebalance_interval,
        )
        metadata.save()
        return metadata
    except Exception:
        shutil.rmtree(session_dir, ignore_errors=True)
        raise


def validate_session_output(session_dir: Path, output_path: Path) -> None:
    try:
        relative_path = output_path.resolve().relative_to(session_dir.resolve())
    except ValueError as exc:
        raise ValueError("`output_csv` must stay within the session directory.") from exc
    validate_output_csv(str(relative_path))


def _validate_subnet_files(session_dir: Path, partitions: int) -> None:
    missing = _missing_subnet_files(session_dir / "sub_net_files", partitions)
    if missing:
        raise ValueError(f"Session is missing files for its {partitions} partitions: {', '.join(missing)}")


def run_session(metadata: SessionMetadata, *, benchmark: bool = False) -> None:
    validate_output_csv(metadata.output_csv)
    validate_session_output(metadata.session_dir, metadata.output_csv_path)
    _validate_subnet_files(metadata.session_dir, metadata.partitions)
    project_root = Path(__file__).resolve().parents[2]
    src_root = project_root / "src"
    env = os.environ.copy()
    env["PARALLEL_SUMO_SUMO_BINARY"] = metadata.sumo_binary
    env["PARALLEL_SUMO_COMPARE"] = "1" if benchmark else "0"
    if benchmark:
        env["PARALLEL_SUMO_TERMINATION_CHECK_INTERVAL"] = "1"
    if metadata.enable_rebalance is not None:
        env["PARALLEL_SUMO_ENABLE_REBALANCE"] = "1" if metadata.enable_rebalance else "0"
    if metadata.partition_method == "kleiden":
        env["PARALLEL_SUMO_REBALANCE_METRIC"] = "active_count"
        env["PARALLEL_SUMO_RUNTIME_MODE"] = "neighbor_sync"
        env["PARALLEL_SUMO_VERIFY_ARRIVALS"] = "1"
        if metadata.enable_rebalance is not None:
            env["PARALLEL_SUMO_DISABLE_REBALANCE"] = "0"
    if metadata.rebalance_interval is not None:
        for field_name in ("WARMUP_STEPS", "GAP_STEPS", "CHECK_INTERVAL"):
            env[f"PARALLEL_SUMO_REBALANCE_{field_name}"] = str(metadata.rebalance_interval)
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{src_root}{os.pathsep}{existing_pythonpath}" if existing_pythonpath else str(src_root)

    command = [
        metadata.mpi_exec,
        *metadata.mpi_args,
        "-n",
        str(metadata.partitions),
        metadata.python_executable,
        "-m",
        "parallel_sumo_open.worker",
        "--session-path",
        str(metadata.session_dir),
        "--detailed-route-file",
        str(metadata.route_file),
        "--simulation-csv-file",
        str(metadata.output_csv_path),
    ]
    subprocess.run(command, check=True, cwd=str(metadata.session_dir), env=env)


def pipeline(config: ProjectConfig, session_name: str | None = None) -> SessionMetadata:
    metadata = prepare_session(config, session_name=session_name)
    run_session(metadata)
    return metadata
