"""Persistent ownership transactions use in-memory collectives, never MPI/SUMO."""

from copy import deepcopy
from importlib import import_module
from threading import Barrier, Thread

import pytest

from parallel_sumo_open.ownership import RegionDirectory


MOVE = {"group": "moving", "source": 0, "target": 1}
HOSTS = {"moving": 0, "tail": 1, "observer": 2}
BUNDLE = {
    "active": {"car": {"lane": "road_0", "position": 25.0, "speed": 7.0}},
    "future": {"future-car": {"depart": 500.0, "durable_loaded": True}},
    "incoming": {"incoming-car": {"status": "queued", "ack_deferred": True}},
}


class World:
    def __init__(self, size=3):
        self.size = size
        self.barrier = Barrier(size, timeout=3)
        self.payloads = {}
        self.events = []
        self.contexts = []

    def comm(self, rank):
        world = self

        class Comm:
            call = 0

            def exchange(self, value, kind, root=0):
                index = self.call
                self.call += 1
                world.payloads[index, rank] = (kind, root, deepcopy(value))
                world.barrier.wait()
                reports = [world.payloads[index, r] for r in range(world.size)]
                assert all(report[:2] == (kind, root) for report in reports)
                result = reports[root][2] if kind == "bcast" else [r[2] for r in reports]
                world.barrier.wait()
                return deepcopy(result)

            def bcast(self, value, root=0):
                return self.exchange(value, "bcast", root)

            def allgather(self, value):
                return self.exchange(value, "allgather")

        return Comm()


class Directory(RegionDirectory):
    def __init__(self, ctx):
        super().__init__({"moving": ["road"], "tail": ["tail"], "observer": ["else"]},
                         HOSTS, rank_count=3, epoch=7)
        self.ctx = ctx

    def commit(self, moves, expected_epoch, *, now=None):
        self.ctx.event("directory_commit")
        self.ctx.inject("directory_commit")
        return super().commit(moves, expected_epoch, now=now)


class Context:
    def __init__(self, world, rank):
        self.world = world
        self.rank = rank
        self.comm = world.comm(rank)
        self.directory = Directory(self)
        self.time = 100.0
        self.fail = None
        self.drift = None
        self.prepared = None
        self.prepared_token = None
        self.received_tokens = []
        self.active = {}
        self.queued = {}
        self.source_present = rank == MOVE["source"]
        self.ordinary_acks = []
        self.collapse = False
        self.collapsed = []
        self.exported_bundle = deepcopy(BUNDLE)

    def now(self):
        return self.time

    def event(self, stage):
        self.world.events.append((stage, self.rank))

    def inject(self, stage):
        if self.drift == stage:
            self.time += 1.0
        if self.fail == stage:
            raise ValueError("injected " + stage)

    def export_region(self, move, hosts):
        self.event("export")
        assert self.rank == move["source"] and self.source_present
        assert hosts["moving"] == move["target"]
        self.inject("export")
        return self.exported_bundle

    def preflight_region(self, move, bundle, hosts):
        self.event("preflight")
        assert bundle == BUNDLE
        assert self.directory.hosts == HOSTS
        self.inject("preflight")
        return "read-only preflight token must be ignored"

    def prepare_region(self, move, bundle, hosts):
        self.event("prepare")
        assert self.rank == move["target"]
        # Partial preparation is discoverable by rollback even if this throws.
        self.prepared = deepcopy(bundle)
        self.inject("prepare")
        self.prepared_token = object()
        return self.prepared_token

    def activate_region(self, move, bundle, hosts, token):
        self.event("activate")
        assert self.world.contexts[move["source"]].source_present
        self.received_tokens.append(token)
        if self.rank == move["target"]:
            assert token is self.prepared_token
            if self.collapse:
                self.collapsed.append("incoming-car")
            self.active.update(deepcopy(bundle["active"]))
            self.queued.update(deepcopy(bundle["future"]))
            self.queued.update(deepcopy(bundle["incoming"]))
            # This callback performs actual pose/time checks before voting.
            assert self.active["car"]["position"] == 25.0
            assert self.time == 100.0
        else:
            assert token is None
        self.inject("activate")

    def rollback_region(self, move, bundle, hosts, token):
        self.event("rollback")
        self.received_tokens.append(token)
        self.prepared = None
        self.active.clear()
        self.queued.clear()
        self.inject("rollback")

    def commit_region(self, move, bundle, hosts, token):
        self.event("commit")
        assert self.world.contexts[move["target"]].active == bundle["active"]
        self.inject("commit")
        if self.rank == move["source"]:
            self.source_present = False

    def finish_region(self, move, bundle, hosts):
        self.event("finish")
        assert self.directory.epoch == 8
        assert self.directory.hosts == hosts
        self.inject("finish")


def run_world(configure=None, moves=None):
    world = World()
    world.contexts = [Context(world, rank) for rank in range(world.size)]
    if configure:
        configure(world.contexts)
    moves = moves or [deepcopy(MOVE) for _ in world.contexts]
    outcomes = [None] * world.size
    errors = [None] * world.size

    def worker(rank):
        try:
            module = import_module("parallel_sumo_open.region_migration")
            outcomes[rank] = module.migrate_region(world.contexts[rank], moves[rank])
        except BaseException as error:
            errors[rank] = error

    threads = [Thread(target=worker, args=(rank,), daemon=True) for rank in range(world.size)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5)
    assert not any(thread.is_alive() for thread in threads), "collective transaction deadlocked"
    return world, outcomes, errors


def assert_consistent(outcomes, committed):
    assert all(outcome == outcomes[0] for outcome in outcomes)
    assert all(outcome.committed is committed for outcome in outcomes)
    assert all(outcome.move == MOVE for outcome in outcomes)


def test_target_pose_verified_globally_before_source_removal_and_directory_publication():
    world, outcomes, errors = run_world()
    assert errors == [None] * 3
    assert_consistent(outcomes, True)
    assert outcomes[0].bundle == BUNDLE
    assert outcomes[0].reason is None
    stages = [stage for stage, _ in world.events]
    assert stages.count("export") == 1
    assert stages.count("preflight") == 3
    assert stages.count("prepare") == 1
    assert max(i for i, stage in enumerate(stages) if stage == "preflight") < stages.index("prepare")
    assert max(i for i, stage in enumerate(stages) if stage == "activate") < stages.index("commit")
    assert max(i for i, stage in enumerate(stages) if stage == "commit") < stages.index("directory_commit")
    assert max(i for i, stage in enumerate(stages) if stage == "directory_commit") < stages.index("finish")
    assert not world.contexts[0].source_present
    for ctx in world.contexts:
        assert ctx.directory.hosts["moving"] == 1
        assert ctx.directory.epoch == 8
        assert ctx.directory.last_moved == {"moving": 100.0}


@pytest.mark.parametrize("stage,rank", [("export", 0), ("preflight", 2), ("prepare", 1), ("activate", 1), ("activate", 2)])
def test_recoverable_callback_failure_rolls_back_every_rank_and_keeps_source(stage, rank):
    world, outcomes, errors = run_world(lambda contexts: setattr(contexts[rank], "fail", stage))
    assert errors == [None] * 3
    assert_consistent(outcomes, False)
    assert stage in outcomes[0].reason
    assert world.contexts[0].source_present
    assert {r for event, r in world.events if event == "rollback"} == {0, 1, 2}
    assert not any(event in {"commit", "directory_commit", "finish"} for event, _ in world.events)
    assert all(ctx.directory.epoch == 7 and ctx.directory.hosts == HOSTS for ctx in world.contexts)
    assert all(ctx.prepared is None and not ctx.active and not ctx.queued for ctx in world.contexts)


def test_partial_prepare_failure_rolls_back_without_a_returned_token():
    world, outcomes, errors = run_world(lambda contexts: setattr(contexts[1], "fail", "prepare"))
    assert errors == [None] * 3
    assert_consistent(outcomes, False)
    assert world.contexts[1].received_tokens == [None]
    assert world.contexts[1].prepared is None


def assert_collective_fatal(errors, phrase):
    assert all(isinstance(error, RuntimeError) for error in errors)
    assert all(type(error).__name__ == "RegionMigrationError" for error in errors)
    assert len({str(error) for error in errors}) == 1
    assert phrase in str(errors[0])


def test_rollback_failure_is_collectively_fatal():
    def configure(contexts):
        contexts[1].fail = "prepare"
        contexts[2].fail = "rollback"

    world, outcomes, errors = run_world(configure)
    assert_collective_fatal(errors, "rollback")
    assert outcomes == [None] * 3
    assert world.contexts[0].source_present


@pytest.mark.parametrize("stage,rank", [("commit", 0), ("commit", 1), ("directory_commit", 2), ("finish", 1)])
def test_failures_after_source_removal_phase_are_collectively_fatal_without_rollback(stage, rank):
    world, outcomes, errors = run_world(lambda contexts: setattr(contexts[rank], "fail", stage))
    assert_collective_fatal(errors, stage)
    assert outcomes == [None] * 3
    assert not any(event == "rollback" for event, _ in world.events)
    if stage == "commit":
        assert not any(event == "directory_commit" for event, _ in world.events)
    if stage == "directory_commit":
        assert not any(event == "finish" for event, _ in world.events)


@pytest.mark.parametrize("stage,rank", [("export", 0), ("preflight", 2), ("prepare", 1), ("activate", 2), ("commit", 0), ("finish", 2)])
def test_simulation_time_drift_is_collectively_fatal(stage, rank):
    world, _, errors = run_world(lambda contexts: setattr(contexts[rank], "drift", stage))
    assert_collective_fatal(errors, "time")
    if stage in {"export", "preflight", "prepare", "activate"}:
        assert world.contexts[0].source_present
        assert {r for event, r in world.events if event == "rollback"} == {0, 1, 2}


def test_rollback_time_drift_is_collectively_fatal():
    def configure(contexts):
        contexts[1].fail = "prepare"
        contexts[2].drift = "rollback"

    _, _, errors = run_world(configure)
    assert_collective_fatal(errors, "time")


def test_epoch_disagreement_rejected_collectively_before_export():
    world, outcomes, errors = run_world(lambda contexts: setattr(contexts[2].directory, "epoch", 8))
    assert errors == [None] * 3
    assert_consistent(outcomes, False)
    assert "epoch" in outcomes[0].reason
    assert not world.events
    assert world.contexts[0].source_present


def test_explicit_stale_epoch_rejected_collectively_before_export():
    moves = [{**MOVE, "expected_epoch": 6} for _ in range(3)]
    world, outcomes, errors = run_world(moves=moves)
    assert errors == [None] * 3
    assert all(not outcome.committed and "epoch" in outcome.reason for outcome in outcomes)
    assert all(outcome == outcomes[0] for outcome in outcomes)
    assert not world.events


def test_invalid_move_is_rejected_before_export():
    moves = [{**MOVE, "source": 2} for _ in range(3)]
    world, outcomes, errors = run_world(moves=moves)
    assert errors == [None] * 3
    assert all(not outcome.committed and "source" in outcome.reason for outcome in outcomes)
    assert not world.events


def test_rank_disagreement_about_move_is_rejected_before_export():
    moves = [deepcopy(MOVE), deepcopy(MOVE), {**MOVE, "target": 2}]
    world, outcomes, errors = run_world(moves=moves)
    assert errors == [None] * 3
    assert_consistent(outcomes, False)
    assert "move" in outcomes[0].reason
    assert not world.events


def test_initial_simulation_times_must_agree():
    world, _, errors = run_world(lambda contexts: setattr(contexts[2], "time", 101.0))
    assert_collective_fatal(errors, "time")
    assert not world.events


def test_directory_change_during_activation_is_rejected_before_source_removal():
    def configure(contexts):
        ctx = contexts[2]
        activate = ctx.activate_region

        def change_epoch(*args):
            activate(*args)
            ctx.directory.epoch += 1

        ctx.activate_region = change_epoch

    world, outcomes, errors = run_world(configure)
    assert errors == [None] * 3
    assert_consistent(outcomes, False)
    assert "epoch" in outcomes[0].reason
    assert world.contexts[0].source_present
    assert not any(stage == "commit" for stage, _ in world.events)


def test_unserializable_export_becomes_collective_rejection():
    world, outcomes, errors = run_world(
        lambda contexts: setattr(contexts[0], "exported_bundle", lambda: None))
    assert errors == [None] * 3
    assert_consistent(outcomes, False)
    assert "export" in outcomes[0].reason
    assert outcomes[0].bundle is None
    assert world.contexts[0].source_present
    assert {rank for stage, rank in world.events if stage == "rollback"} == {0, 1, 2}


def test_inability_to_verify_time_is_collectively_fatal():
    def configure(contexts):
        ctx = contexts[2]
        activate = ctx.activate_region

        def lose_clock(*args):
            activate(*args)

            def broken_clock():
                raise ValueError("clock unavailable")

            ctx.now = broken_clock

        ctx.activate_region = lose_clock

    world, _, errors = run_world(configure)
    assert_collective_fatal(errors, "time")
    assert world.contexts[0].source_present
    assert {rank for stage, rank in world.events if stage == "rollback"} == {0, 1, 2}


def test_future_and_incoming_durable_loaded_state_commits_with_ack_still_deferred():
    world, outcomes, errors = run_world()
    assert errors == [None] * 3
    assert_consistent(outcomes, True)
    assert world.contexts[1].queued == {**BUNDLE["future"], **BUNDLE["incoming"]}
    assert "future-car" not in world.contexts[1].active
    assert world.contexts[1].queued["incoming-car"]["ack_deferred"] is True
    assert all(not ctx.ordinary_acks for ctx in world.contexts)


def test_all_rank_activation_allows_collapse_callback_before_commit():
    world, outcomes, errors = run_world(lambda contexts: setattr(contexts[1], "collapse", True))
    assert errors == [None] * 3
    assert_consistent(outcomes, True)
    assert world.contexts[1].collapsed == ["incoming-car"]
    assert {rank for stage, rank in world.events if stage == "activate"} == {0, 1, 2}
    assert list(world.contexts[1].queued).count("incoming-car") == 1
    assert all(not ctx.ordinary_acks for ctx in world.contexts)
