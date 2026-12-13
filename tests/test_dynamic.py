from unittest.mock import Mock

import pytest

from parallel_sumo_open import dynamic
from parallel_sumo_open.dynamic import (
    _compute_imbalance_index,
    _decide_rebalance,
    _should_rebalance,
)
from parallel_sumo_open.transfer import TransferLedger


def test_compute_imbalance_index_returns_zero_for_equal_counts() -> None:
    assert _compute_imbalance_index([50, 50, 50, 50]) == 0.0


def test_planner_does_not_rebuild_target_id_sets_for_every_greedy_move(monkeypatch):
    reads = []

    class State(dict):
        def __getitem__(self, key):
            if key == "loaded":
                reads.append(key)
            return super().__getitem__(key)

    groups = [dict(road=f"road-{i}", vehicles=[dict(vehicle_id=f"v-{i}")]) for i in range(100)]
    states = [State(active_count=100 if rank == 0 else 0, compute_seconds=1.0 if rank == 0 else 0.0,
                    groups=groups if rank == 0 else [], loaded=set(), blocked=set(), occupied=set())
              for rank in range(4)]
    monkeypatch.setattr(dynamic, "DEFAULT_REBALANCE_MAX_FRACTION", 0.25)
    result = dynamic._plan_rebalance_groups(states)
    assert len(result["plan"]) == 25
    assert len(reads) <= len(states) * (len(groups) + 1)


def test_planner_reuses_equal_cost_group_candidates_during_selection(monkeypatch):
    reads = []

    class Group(dict):
        def __getitem__(self, key):
            if key == "vehicles":
                reads.append(key)
            return super().__getitem__(key)

    groups = [Group(road=f"road-{i}", vehicles=[dict(vehicle_id=f"v-{i}")]) for i in range(100)]
    states = [dict(active_count=100 if rank == 0 else 0, compute_seconds=1.0 if rank == 0 else 0.0,
                   groups=groups if rank == 0 else [], loaded=set(), blocked=set(), occupied=set())
              for rank in range(4)]
    monkeypatch.setattr(dynamic, "DEFAULT_REBALANCE_MAX_FRACTION", 0.25)
    result = dynamic._plan_rebalance_groups(states)
    assert len(result["plan"]) == 25
    assert [group["road"] for group in result["plan"]] == [f"road-{i}" for i in range(25)]
    assert len(reads) <= 4 * len(groups)


def test_planner_uses_measured_work_instead_of_equal_vehicle_cost(monkeypatch):
    groups = [dict(road="heavy", work=8, vehicles=[dict(vehicle_id="heavy")]),
              dict(road="light", work=2, vehicles=[dict(vehicle_id="light")])]
    states = [dict(active_count=2, active_work=10, compute_seconds=10, groups=groups,
                   loaded=set(), blocked=set(), occupied=set()),
              dict(active_count=1, active_work=5, compute_seconds=5, groups=[],
                   loaded=set(), blocked=set(), occupied=set())]
    monkeypatch.setattr(dynamic, "DEFAULT_REBALANCE_MAX_FRACTION", 0.5)
    plan = dynamic._plan_rebalance_groups(states)["plan"]
    assert [group["road"] for group in plan] == ["light"]


def test_cpu_work_model_accounts_for_lane_count_speed_and_edge_events():
    model = (1.0, 0.5, 0.2, 8.0)
    assert dynamic._estimate_cpu_work(0, 1, 100, model) == 6
    assert dynamic._estimate_cpu_work(10, 3, 100, model) > dynamic._estimate_cpu_work(10, 1, 100, model)
    assert dynamic._estimate_cpu_work(10, 1, 50, model) > dynamic._estimate_cpu_work(10, 1, 500, model)


def test_compute_imbalance_index_matches_expected_ratio() -> None:
    assert _compute_imbalance_index([80, 40, 40, 40]) == 0.30


def test_compute_imbalance_index_returns_zero_for_no_active_vehicles() -> None:
    assert _compute_imbalance_index([0, 0, 0, 0]) == 0.0


def test_should_rebalance_blocks_during_warmup() -> None:
    assert _should_rebalance(
        step=100.0,
        last_rebalance_step=None,
        active_counts=[80, 40, 40, 40],
        warmup_steps=300.0,
        imbalance_threshold=0.20,
        min_rebalance_gap=300.0,
    ) is False


def test_should_rebalance_blocks_below_threshold() -> None:
    assert _should_rebalance(
        step=400.0,
        last_rebalance_step=None,
        active_counts=[55, 50, 45, 50],
        warmup_steps=300.0,
        imbalance_threshold=0.20,
        min_rebalance_gap=300.0,
    ) is False


def test_should_rebalance_blocks_within_cooldown() -> None:
    assert _should_rebalance(
        step=500.0,
        last_rebalance_step=350.0,
        active_counts=[80, 40, 40, 40],
        warmup_steps=300.0,
        imbalance_threshold=0.20,
        min_rebalance_gap=300.0,
    ) is False


def test_should_rebalance_allows_rebalance_when_gate_conditions_pass() -> None:
    assert _should_rebalance(
        step=700.0,
        last_rebalance_step=350.0,
        active_counts=[80, 40, 40, 40],
        warmup_steps=300.0,
        imbalance_threshold=0.20,
        min_rebalance_gap=300.0,
    ) is True


def test_decide_rebalance_skips_startup_step_point_five() -> None:
    should_rebalance, next_last_step = _decide_rebalance(
        step=0.5,
        last_rebalance_step=None,
        active_counts=[83, 117],
        warmup_steps=300.0,
        imbalance_threshold=0.20,
        min_rebalance_gap=300.0,
    )

    assert should_rebalance is False
    assert next_last_step is None


def test_decide_rebalance_updates_last_step_when_triggered() -> None:
    should_rebalance, next_last_step = _decide_rebalance(
        step=700.0,
        last_rebalance_step=350.0,
        active_counts=[80, 40, 40, 40],
    )

    assert should_rebalance is True
    assert next_last_step == 700.0


def test_initializing_future_vehicle_does_not_create_a_subscription(monkeypatch):
    traci = Mock()
    monkeypatch.setattr(dynamic, "traci", traci)

    dynamic.init_simulation({"later": (["e"], "120")}, {"e": 0}, 0, {"later": [["e"]]})

    traci.vehicle.add.assert_called_once_with(
        vehID="later", routeID="later", depart="120", departPos=0, departLane="allowed",
    )
    traci.vehicle.subscribe.assert_not_called()


def test_rebalance_route_is_exact_current_segment_suffix():
    assert dynamic._get_rebalance_route(["b", "c", "d"], "c", 1, 1) == ["c", "d"]
    assert dynamic._get_rebalance_route(["a", "b", "a", "d"], "a", 2, 3) == ["a", "d"]


@pytest.mark.parametrize("edge,index", [("wrong", 1), (":junction", 1), ("b", -1), ("d", 9)])
def test_rebalance_route_rejects_inconsistent_or_internal_position(edge, index):
    assert dynamic._get_rebalance_route(["b", "c", "d"], edge, index, 1) == []


@pytest.mark.parametrize("step,last", [(0.5, None), (299.5, None), (321.5, None), (320.5, 300.5)])
def test_rebalance_gate_skips_all_communication_and_context_reads(step, last):
    comm = Mock()
    counts = {"v": 0}
    result = dynamic.sumo_snapshot_v3(step, 0, comm, {}, {}, counts, Mock(), last)
    assert result == (counts, last)
    assert comm.mock_calls == []


def test_failed_checkpoint_is_not_retried_twice_at_same_logical_time():
    ledger = TransferLedger()
    ledger.rebalance_stats["last_step"] = 320.5
    comm = Mock()
    comm.gather.side_effect = AssertionError("checkpoint repeated without advancing its cadence")
    assert dynamic.sumo_snapshot_v3(320.5, 0, comm, {}, {}, {}, ledger, None) == ({}, None)
    assert comm.mock_calls == []


def test_failed_attempt_cooldown_skips_collectives_without_claiming_success():
    ledger = TransferLedger()
    ledger.rebalance_stats["last_attempt"] = 300.5
    comm = Mock()
    comm.gather.side_effect = AssertionError("attempt cooldown must be local")
    assert dynamic.sumo_snapshot_v3(320.5, 0, comm, {}, {}, {}, ledger, None) == ({}, None)
    assert comm.mock_calls == []
