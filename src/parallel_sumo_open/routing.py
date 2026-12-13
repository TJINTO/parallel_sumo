from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import xml.etree.ElementTree as ET


DEPART_OPTIONS = {"departLane", "departPos", "departSpeed"}
ARRIVAL_OPTIONS = {"arrivalLane", "arrivalPos", "arrivalSpeed"}


@dataclass(frozen=True)
class VehicleDemand:
    edges: list[str]
    depart: str
    options: dict[str, str]


def segment_vehicle_options(options, *, first=False, last=False) -> dict[str, str]:
    return {
        name: value for name, value in options.items()
        if name == "typeID" or (first and name in DEPART_OPTIONS) or (last and name in ARRIVAL_OPTIONS)
    }


def _read_route_edges(route: ET.Element, label: str) -> list[str]:
    if len(route) or route.get("repeat", "0") != "0":
        raise ValueError(f"{label}: route stops and repeats are unsupported")
    edges = route.get("edges", "").split()
    if not edges:
        raise ValueError(f"{label}: route has no edges")
    return edges


def read_route_demand(
    route_file: str | Path,
) -> tuple[dict[str, VehicleDemand], list[ET.Element]]:
    root = ET.parse(route_file).getroot()
    if root.tag != "routes":
        raise ValueError(f"{route_file}: expected a <routes> document")

    named_routes: dict[str, list[str]] = {}
    vehicle_types: list[ET.Element] = []
    for element in root:
        if element.tag == "route":
            route_id = element.get("id")
            if not route_id or route_id in named_routes:
                raise ValueError(f"{route_file}: missing or duplicate route ID {route_id!r}")
            named_routes[route_id] = _read_route_edges(element, f"Route {route_id!r}")
        elif element.tag == "vType":
            vehicle_types.append(element)
        elif element.tag != "vehicle":
            raise ValueError(f"{route_file}: unsupported demand element <{element.tag}>")

    vehicles: dict[str, VehicleDemand] = {}
    for vehicle in root.findall("vehicle"):
        vehicle_id = vehicle.get("id")
        depart = vehicle.get("depart")
        if not vehicle_id or not depart:
            raise ValueError(f"{route_file}: each vehicle requires an ID and depart time")
        if vehicle_id in vehicles:
            raise ValueError(f"{route_file}: duplicate vehicle ID {vehicle_id!r}")
        route_id = vehicle.get("route")
        inline = vehicle.findall("route")
        if len(inline) != len(vehicle) or len(inline) + (route_id is not None) != 1:
            raise ValueError(f"Vehicle {vehicle_id!r} requires one route and supports no other child elements")
        if route_id is not None:
            if route_id not in named_routes:
                raise ValueError(f"Vehicle {vehicle_id!r} references unknown route {route_id!r}")
            edges = named_routes[route_id]
        else:
            edges = _read_route_edges(inline[0], f"Vehicle {vehicle_id!r}")
        options = {
            name: value for name, value in vehicle.attrib.items()
            if name in DEPART_OPTIONS or name in ARRIVAL_OPTIONS
        }
        unsupported = vehicle.attrib.keys() - options.keys() - {"id", "depart", "route", "type", "color"}
        if unsupported:
            raise ValueError(f"Vehicle {vehicle_id!r} has unsupported attributes: {', '.join(sorted(unsupported))}")
        if "type" in vehicle.attrib:
            options["typeID"] = vehicle.attrib["type"]
        vehicles[vehicle_id] = VehicleDemand(edges, depart, options)
    # Older randomTrips sessions could reference the default generated ID without defining it.
    if any(vehicle.options.get("typeID") == "veh_passenger" for vehicle in vehicles.values()) and not any(
        vehicle_type.get("id") == "veh_passenger" for vehicle_type in vehicle_types
    ):
        vehicle_types.append(ET.Element("vType", {"id": "veh_passenger", "vClass": "passenger"}))
    return vehicles, vehicle_types


def find_partition(edge_id: str, partitions: dict[int, list[str]]) -> int | None:
    for partition_id, edges in partitions.items():
        if edge_id in edges:
            return partition_id
    return None


def parse_vehicle_routes(detailed_route_file: str | Path) -> dict[str, list[str]]:
    vehicles, _ = read_route_demand(detailed_route_file)
    return {vehicle_id: vehicle.edges for vehicle_id, vehicle in vehicles.items()}


def decompose_route_v3(detailed_route_file: str | Path, partitions: dict[int, list[str]]) -> tuple[dict[int, list[tuple[dict[str, str], list[str]]]], dict[str, list[list[str]]]]:
    return decompose_routes(parse_vehicle_routes(detailed_route_file), partitions)


def decompose_routes(
    detailed_routes: dict[str, list[str]], partitions: dict[int, list[str]],
) -> tuple[dict[int, list[tuple[dict[str, str], list[str]]]], dict[str, list[list[str]]]]:
    route_sets: dict[int, list[tuple[dict[str, str], list[str]]]] = {partition_id: [] for partition_id in partitions.keys()}
    vehicle_route_info: dict[str, list[list[str]]] = {}
    partition_by_edge: dict[str, int] = {}
    for partition_id, partition_edges in partitions.items():
        for edge in partition_edges:
            partition_by_edge.setdefault(edge, partition_id)

    for vehicle_id, edges in detailed_routes.items():
        if not edges:
            continue

        segmented_edges = []
        for edge in edges:
            partition_id = partition_by_edge.get(edge)
            if partition_id is None:
                raise KeyError(f"Edge `{edge}` is not present in any partition.")
            segmented_edges.append((partition_id, edge))

        segments: list[list[tuple[int, str]]] = []
        current_segment = [segmented_edges[0]]
        for idx in range(1, len(segmented_edges)):
            if segmented_edges[idx][0] == segmented_edges[idx - 1][0]:
                current_segment.append(segmented_edges[idx])
            else:
                segments.append(current_segment)
                current_segment = [segmented_edges[idx]]
        segments.append(current_segment)

        vehicle_route_info[vehicle_id] = []
        for segment in segments:
            partition_ids = [partition_id for partition_id, _ in segment]
            path = [edge_id for _, edge_id in segment]
            trip_attributes = {
                "id": vehicle_id,
                "from": path[0],
                "to": path[-1],
            }
            route_sets[partition_ids[0]].append((trip_attributes, path))
            vehicle_route_info[vehicle_id].append(path)

    return route_sets, vehicle_route_info
