"""Regional decisions depend on traffic, never on OS scheduling jitter."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from parallel_sumo_open import regional_runtime as rr
from parallel_sumo_open.ownership import RegionDirectory


def scene():
    owners = dict(up=0, throat=0, down=1, busy=2, spare=2)
    directory = RegionDirectory({k: [k] for k in owners}, owners, 3)
    states = [
        dict(rank=0, compute_seconds=.5, groups=dict(
            up=dict(active_work=14), throat=dict(active_work=4, future_work=2))),
        dict(rank=1, compute_seconds=.01, groups=dict(down=dict(active_work=18))),
        dict(rank=2, compute_seconds=.7, groups=dict(
            busy=dict(active_work=46, blocked=True), spare=dict(active_work=14)))]
    links = dict(up=dict(throat=7), throat=dict(down=21), down=dict(throat=10))
    return directory, states, links


def plan(directory, states, links, opening=False):
    return rr.plan_traffic_moves(directory, states, links, now=64,
                                 opening=opening, communication_weight=.25)


def test_reciprocal_cut_can_close_without_increasing_peak_load():
    d, states, links = scene()
    old = deepcopy(states)
    assert plan(d, states, links, True) == [dict(group='throat', source=0, target=1)]
    assert states == old and d.hosts['throat'] == 0 and not d.epoch


@pytest.mark.parametrize('blocked', ['pending', 'stop', 'residence', 'overload', 'no_gain'])
def test_opening_move_preserves_safety_and_work_budget(blocked):
    d, states, links = scene()
    if blocked == 'pending':
        states[0]['groups']['throat']['pending_count'] = 1
    if blocked == 'stop':
        states[0]['groups']['throat']['blocked'] = True
    if blocked == 'residence':
        d.last_moved['throat'] = 50
    if blocked == 'overload':
        states[1]['groups']['down']['active_work'] = 59
    if blocked == 'no_gain':
        links['up']['throat'] = 45
    assert all(m['group'] != 'throat' for m in plan(d, states, links, True))


def test_live_load_migration_is_unchanged_by_clocks_or_iteration_order():
    d, states, links = scene()
    move = [dict(group='spare', source=2, target=1)]
    assert plan(d, states, links) == move
    for row, seconds in zip(states, [0., 3.5, .000001]):
        row['compute_seconds'] = seconds
        row['groups'] = dict(reversed(list(row['groups'].items())))
    assert plan(d, states[::-1], links) == move
    states[2]['groups']['spare']['blocked'] = True
    assert plan(d, states, links) == []


@pytest.mark.parametrize("condition", ["move", "pinned", "changed_owner", "adds_cuts", "rejected"])
def test_peak_rank_can_join_a_busy_short_entry_to_its_current_receiver(condition):
    d, states, links = scene()
    states[2]['groups']['bridge'] = dict(active_work=.1, blocked=condition == 'pinned')
    d = RegionDirectory({**d.groups, 'bridge': ['b']}, {**d.hosts, 'bridge': 2}, 3)
    links['bridge'] = dict(down=60)
    links['up']['bridge'] = 61
    if condition == 'rejected':
        d.last_moved['bridge'] = 50
    if condition == 'adds_cuts':
        links['busy'] = dict(bridge=90)
    if condition == 'changed_owner':
        d.commit([dict(group='down', source=1, target=0)], 0)
        states[0]['groups']['down'] = states[1]['groups'].pop('down')
    moves = rr.plan_traffic_moves(d, states, links, now=65, opening=False,
        communication_weight=.25, short_entries={'bridge': {'down': 60}})
    if condition in ('move', 'changed_owner'):
        assert moves == [dict(group='bridge', source=2,
                              target=0 if condition == 'changed_owner' else 1)]
    else:
        assert not any(m['group']=='bridge' for m in moves)


def test_traffic_policy_checkpoint_does_not_consult_wall_costs():
    ctx = rr.RegionRuntime.__new__(rr.RegionRuntime)
    ctx.directory, states, ctx.group_links = scene()
    for row in states:
        for g in row['groups'].values():
            g['blocked'] = True
    ctx.rank, ctx.enabled, ctx.replaying = 0, True, False
    ctx.schedule, ctx.stats = {}, {}
    ctx.step, ctx.warmup, ctx.interval = 64.5, 32, 64
    ctx.horizon, ctx.short_entries = 300, {}
    ctx.now = lambda: 65
    ctx.compute_seconds, ctx.controller_seconds = .001, 500
    ctx.traffic_planning = True
    ctx.refresh_active = lambda: None
    ctx._load_state = lambda: states[0]
    ctx.comm = SimpleNamespace(gather=lambda row, root: states, bcast=lambda x, root: x,
        allgather=lambda _: pytest.fail('traffic decisions must not depend on wall time'))
    assert not ctx.checkpoint()
    assert ctx.stats['checkpoints'] == 1


def test_elapsed_policy_retains_its_cost_gate():
    ctx = rr.RegionRuntime.__new__(rr.RegionRuntime)
    ctx.enabled, ctx.traffic_planning, ctx.replaying = True, False, False
    ctx.schedule, ctx.stats = {}, {}
    ctx.step, ctx.warmup, ctx.interval = 32.5, 32, 64
    ctx.refresh_active = lambda: None
    ctx.compute_seconds, ctx.controller_seconds = .001, 1
    ctx.comm = SimpleNamespace(allgather=lambda pair: [pair, (0, .25)])
    ctx.checkpoint()
    assert not ctx.stats and ctx.compute_seconds == .001
    ctx.step = 64.5
    ctx.checkpoint()
    assert ctx.stats == {"unamortized_checks": 1} and ctx.compute_seconds == 0


def test_short_entry_forecast_counts_cross_group_visits_and_keeps_group_ids(monkeypatch):
    ctx = rr.RegionRuntime.__new__(rr.RegionRuntime)
    ctx.rank = 0
    ctx.directory = RegionDirectory(dict(a=['e'], b=['f','g']), dict(a=1, b=1), 3)
    ctx.routes = dict(x=['e','f','g'], y=['e','f'])
    ctx.departures = dict(x=0, y=1)
    ctx.comm = SimpleNamespace(bcast=lambda data, root: data)
    ctx.t = SimpleNamespace(lane=SimpleNamespace(
        getLength=lambda lane: 30 if lane == 'e_0' else 12,
        getMaxSpeed=lambda lane: 10))
    ctx.work_model = None
    monkeypatch.setenv("PARALLEL_SUMO_REGION_MIN_BOUNDARY_LENGTH", "15")
    result = ctx._forecast()
    assert ctx.short_entries == {"a": {"b": 2}}
    assert result[2] == {"a": {"b": 2}}
    monkeypatch.setenv("PARALLEL_SUMO_REGION_MIN_BOUNDARY_LENGTH", "0")
    ctx._forecast()
    assert ctx.short_entries == {}


def test_zero_communication_weight_does_not_enable_opening_exception():
    d, states, links = scene()
    assert rr.plan_traffic_moves(d, states, links, now=33, opening=True,
        communication_weight=0) == [dict(group='spare', source=2, target=1)]
