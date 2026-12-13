"""Regression tests for the trajectory-free persistent runtime."""
from types import SimpleNamespace

import pytest

from parallel_sumo_open import regional_runtime as rr, simulation as sim
from parallel_sumo_open.transfer import PendingTransfer, TransferLedger


class ActiveSet(set):
    """Deliberately unstable iteration catches reliance on hash ordering."""
    scans = 0

    def __iter__(self):
        self.scans += 1
        return iter(sorted(set.copy(self), reverse=True))


@pytest.mark.parametrize("bulk", [True, False])
def test_sparse_snapshot_order_ignores_set_order_and_keeps_deferred(monkeypatch, bulk):
    active = ActiveSet(["z", "a", "m", "through", "behind", "blocked"])
    if bulk:
        active.update(str(i) for i in range(100))
    ledger = TransferLedger(
        boundary_lanes={"a": "A_0", "z": "Z_0", "behind": "C_0", "blocked": "B_0"},
        deferred_stops={"m": (), "future": ()})
    lanes = {"A_0": ("a",), "Z_0": ("removed", "z"), "C_0": ("through", "behind")}
    vehicle = SimpleNamespace(getSpeed=lambda vid: 4, getRouteIndex=lambda vid: 2,
        getLanePosition=lambda vid: 7 if vid == "through" else 5,
        getLaneID=lambda vid: ledger.boundary_lanes[vid])
    monkeypatch.setattr(sim, "traci", SimpleNamespace(vehicle=vehicle,
        lane=SimpleNamespace(getLastStepVehicleIDs=lanes.__getitem__)))
    monkeypatch.setattr(sim, "get_vehicle_attributes", lambda v: ("M", 0, 0, 3, "0", "M_0", 3, 1))
    snaps = sim._collect_vehicle_snapshots(active, ledger=ledger,
                route_offsets={"m": 8}, blocked_source_lanes={"B_0"})
    result = [(s.vehicle_id, s.route_index) for s in snaps]
    if bulk:
        assert result == [("a", 2), ("m", 9), ("z", 2)]
        assert active.scans <= 1
    else:
        # The regular per-vehicle path checks leaders and holds later, in outbound().
        assert result == [("a", 2), ("behind", 2), ("blocked", 2), ("m", 9), ("z", 2)]


def test_only_migration_and_late_removal_need_a_second_physical_read():
    ctx = rr.RegionRuntime.__new__(rr.RegionRuntime)
    calls = []
    ctx.refresh_active = lambda: calls.append("read")
    ctx.checkpoint = lambda: None
    ctx.after_removal(())
    assert calls == []
    ctx.after_removal(("late",))
    assert calls == ["read"]
    ctx.checkpoint = lambda: True
    ctx.after_removal(())
    assert calls == ["read", "read"]


def test_wire_payload_copies_route_without_recursively_copying_ids():
    class Edge(str):
        def __deepcopy__(self, memo):
            pytest.fail("Edge IDs are immutable")
    pending = PendingTransfer("id", "v", 1, 2, 5, "a_1", 9, 4, [Edge("b")], 2)
    payload = rr.transfer_payload(pending, 7, speed_factor=1, type_id="car")
    assert payload == dict(kind="transfer", epoch=7, transfer_id="id", vehicle_id="v",
        from_rank=1, to_rank=2, transfer_count=5, lane_id="a_1", lane_position=9,
        speed=4, route_segment=["b"], speed_factor=1, type_id="car")
    payload["route_segment"].append("c")
    assert pending.route_segment == ["b"]
