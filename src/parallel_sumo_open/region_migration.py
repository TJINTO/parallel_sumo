"""Collective persistent ownership transactions without importing MPI or SUMO.

Every rank calls :func:`migrate_region` with the same move while simulation time
is frozen. Context callbacks implement simulator-specific operations; this
module only coordinates their votes and the replicated ownership directory.
"""
from __future__ import annotations

import math
import pickle
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class MigrationOutcome:
    committed: bool
    move: dict
    bundle: Any
    reason: str | None = None


class RegionMigrationError(RuntimeError):
    """The transaction cannot safely continue or be retried in this run."""


def _error(error: Exception) -> str:
    return f"{type(error).__name__}: {error}"


def _time(ctx) -> float:
    value = float(ctx.now())
    if not math.isfinite(value) or value < 0:
        raise ValueError("simulation time must be finite and nonnegative")
    return value


def _reason(stage: str, reports: list[dict]) -> str | None:
    errors = [f"rank {rank}: {report[key]}"
              for rank, report in enumerate(reports)
              for key in ("error", "time_error") if report.get(key)]
    return f"{stage}: " + "; ".join(errors) if errors else None


def _vote(ctx, stage: str, initial_time: float, error=None):
    time_error = None
    try:
        current = _time(ctx)
        if current != initial_time:
            time_error = f"simulation time changed from {initial_time} to {current}"
    except Exception as exc:
        time_error = "could not verify simulation time: " + _error(exc)
    reports = ctx.comm.allgather({"error": error, "time_error": time_error})
    return _reason(stage, reports), any(report["time_error"] for report in reports)


def migrate_region(ctx, move: dict) -> MigrationOutcome:
    """Move one road group after every rank has verified target activation.

    ``ctx`` supplies ``rank``, an object ``comm`` with ``allgather``/``bcast``,
    ``directory``, ``now()``, and these callbacks::

        export_region(move, hosts)                    # source only
        preflight_region(move, bundle, hosts)          # all, read only
        prepare_region(move, bundle, hosts) -> token   # target only
        activate_region(move, bundle, hosts, token)    # all
        rollback_region(move, bundle, hosts, token)    # all on rejection
        commit_region(move, bundle, hosts, token)      # all; source may delete
        finish_region(move, bundle, hosts)             # all after publication

    ``hosts`` is the previewed directory. Preflight's return value is ignored;
    the preparation token stays local to the target. A throwing prepare must
    retain enough context to roll back partial preparation with ``token=None``.
    Export failure passes ``bundle=None`` to rollback. Activation must verify
    actual target pose and preserve source state until commit; other ranks may
    update retained routes or collapse redundant transfer state in activation.

    Bundles may include durable future departures and queued incoming records.
    Collective readiness is an ownership vote, never an ordinary insertion ACK.
    Callbacks must keep those ACKs deferred until actual departure and must not
    advance simulation time. Communication/process failures are outside this
    callback-error protocol and require the caller's MPI failure policy.

    Rejections return the same outcome on every rank. Rollback failure, time
    drift, or a failure once commit starts raises ``RegionMigrationError`` on
    every rank. The directory is published only after all commit callbacks pass.
    A move may include ``expected_epoch`` (or ``epoch``) to reject stale plans.
    """
    report = {"move": move, "epoch": None, "hosts": None,
              "preview": None, "time": None, "error": None, "time_error": None}
    try:
        report["time"] = _time(ctx)
    except Exception as exc:
        report["time_error"] = "could not read simulation time: " + _error(exc)
    try:
        move = dict(move)
        report["move"] = move
        old_epoch = ctx.directory.epoch
        report["epoch"] = old_epoch
        report["hosts"] = dict(ctx.directory.hosts)
        expected = move.get("expected_epoch", move.get("epoch", old_epoch))
        if "expected_epoch" in move and "epoch" in move and move["epoch"] != expected:
            raise ValueError("conflicting expected epoch fields")
        report["preview"] = dict(ctx.directory.preview([move], expected))
    except Exception as exc:
        report["error"] = _error(exc)
    reports = ctx.comm.allgather(report)
    first = reports[0]
    agreed_move = first["move"]
    time_reason = _reason("validation", [{"time_error": r["time_error"]} for r in reports])
    if time_reason:
        raise RegionMigrationError(time_reason)
    if any(r["time"] != first["time"] for r in reports):
        raise RegionMigrationError("validation: simulation time differs between ranks")
    reason = _reason("validation", reports)
    if not reason:
        for key in ("move", "epoch", "hosts", "preview"):
            if any(r[key] != first[key] for r in reports):
                reason = f"validation: {key} differs between ranks"
                break
    if reason:
        return MigrationOutcome(False, agreed_move, None, reason)

    move = agreed_move
    old_epoch, old_hosts = first["epoch"], first["hosts"]
    hosts, initial_time = dict(first["preview"]), first["time"]
    bundle, token = None, None

    def rollback(reason, fatal=False):
        error = None
        try:
            ctx.rollback_region(move, bundle, hosts, token)
        except Exception as exc:
            error = _error(exc)
        rollback_reason, drift = _vote(ctx, "rollback", initial_time, error)
        if rollback_reason:
            raise RegionMigrationError(reason + "; " + rollback_reason)
        if fatal or drift:
            raise RegionMigrationError(reason)
        return MigrationOutcome(False, move, bundle, reason)

    envelope = None
    if ctx.rank == move["source"]:
        try:
            bundle = ctx.export_region(move, hosts)
            # Reject an unserializable export before other ranks enter a bcast
            # that the root cannot complete. MPI object collectives use pickle.
            pickle.dumps(bundle)
            envelope = {"bundle": bundle, "error": None}
        except Exception as exc:
            envelope = {"bundle": None, "error": _error(exc)}
    envelope = ctx.comm.bcast(envelope, root=move["source"])
    bundle = envelope["bundle"]
    error = envelope["error"] if ctx.rank == move["source"] else None
    reason, drift = _vote(ctx, "export", initial_time, error)
    if reason:
        return rollback(reason, drift)

    for stage in ("preflight", "prepare", "activate"):
        error = None
        try:
            if stage == "preflight":
                ctx.preflight_region(move, bundle, hosts)
            elif stage == "prepare":
                if ctx.rank == move["target"]:
                    token = ctx.prepare_region(move, bundle, hosts)
            else:
                ctx.activate_region(move, bundle, hosts, token)
        except Exception as exc:
            error = _error(exc)
        reason, drift = _vote(ctx, stage, initial_time, error)
        if reason:
            return rollback(reason, drift)

    # Detect a callback changing the directory before crossing the irreversible
    # source-removal boundary, rather than learning about it at publication.
    error = None
    try:
        if dict(ctx.directory.hosts) != old_hosts:
            raise ValueError("directory hosts changed during transaction")
        if dict(ctx.directory.preview([move], old_epoch)) != hosts:
            raise ValueError("preview hosts changed during transaction")
    except Exception as exc:
        error = _error(exc)
    reason, drift = _vote(ctx, "before commit", initial_time, error)
    if reason:
        return rollback(reason, drift)

    for stage in ("commit", "directory_commit", "finish"):
        error = None
        try:
            if stage == "commit":
                ctx.commit_region(move, bundle, hosts, token)
            elif stage == "directory_commit":
                ctx.directory.commit([move], old_epoch, now=initial_time)
            else:
                ctx.finish_region(move, bundle, hosts)
        except Exception as exc:
            error = _error(exc)
        reason, _ = _vote(ctx, stage, initial_time, error)
        if reason:
            raise RegionMigrationError(reason)
    return MigrationOutcome(True, move, bundle)
