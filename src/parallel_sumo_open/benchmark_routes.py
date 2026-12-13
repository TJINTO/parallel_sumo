from __future__ import annotations

import argparse
import re
from pathlib import Path

ROUTES_OPEN_TAG = (
    '<routes xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance" '
    'xsi:noNamespaceSchemaLocation="http://sumo.dlr.de/xsd/routes_file.xsd">'
)
DEFAULT_VTYPE = '    <vType id="veh_passenger" vClass="passenger" />'
VEHICLE_BLOCK_RE = re.compile(r"(<vehicle\b.*?</vehicle>)", re.DOTALL)


def extract_vehicle_blocks(route_text: str) -> list[str]:
    return VEHICLE_BLOCK_RE.findall(route_text)


def select_evenly_spaced_indices(total: int, count: int) -> list[int]:
    if total <= 0:
        raise ValueError("total must be positive")
    if count <= 0:
        raise ValueError("count must be positive")
    if count > total:
        raise ValueError("count cannot exceed total")
    if count == 1:
        return [0]

    return [int(i * (total - 1) / (count - 1)) for i in range(count)]


def build_routes_document(vehicle_blocks: list[str]) -> str:
    body = "\n".join(vehicle_blocks)
    return (
        "<?xml version='1.0' encoding='utf-8'?>\n"
        f"{ROUTES_OPEN_TAG}\n"
        f"{DEFAULT_VTYPE}\n"
        f"{body}\n"
        "</routes>\n"
    )


def write_evenly_sampled_routes(source: Path, destination: Path, count: int | None = None) -> int:
    route_text = source.read_text(encoding="utf-8")
    vehicle_blocks = extract_vehicle_blocks(route_text)
    if not vehicle_blocks:
        raise ValueError(f"no vehicle blocks found in {source}")

    selected_blocks = vehicle_blocks
    if count is not None and count != len(vehicle_blocks):
        indices = select_evenly_spaced_indices(len(vehicle_blocks), count)
        selected_blocks = [vehicle_blocks[index] for index in indices]

    destination.write_text(build_routes_document(selected_blocks), encoding="utf-8")
    return len(selected_blocks)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate benchmark route files that span the full source demand horizon."
    )
    parser.add_argument("--source", required=True, type=Path, help="Source SUMO route file")
    parser.add_argument("--destination", required=True, type=Path, help="Output route file")
    parser.add_argument(
        "--count",
        type=int,
        default=None,
        help="Number of vehicles to keep. Omit to keep all vehicles.",
    )
    args = parser.parse_args()

    written = write_evenly_sampled_routes(args.source, args.destination, args.count)
    print(f"WROTE={written}")
    print(f"DEST={args.destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
