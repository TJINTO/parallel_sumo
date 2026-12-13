from types import SimpleNamespace

import pytest

from parallel_sumo_open import regional_runtime as runtime
from parallel_sumo_open.ownership import RegionDirectory
from parallel_sumo_open.transfer import IncomingTransfer, TransferLedger


def context(wait=0, depart=200, incoming=False):
    ctx = runtime.RegionRuntime.__new__(runtime.RegionRuntime)
    ctx.rank = 0
    ctx.directory = RegionDirectory({'a': ['a'], 'b': ['b']}, {'a': 0, 'b': 1}, 2)
    ctx.routes = {'v': ['a', 'b'], 'future': ['a', 'b']}
    ctx.active = {'v'}
    ctx.future = {'future'}
    ctx.departures = {'future': str(depart)}
    ctx.ledger = TransferLedger()
    ctx.counts = {}
    ctx.history_support = {}
    if incoming:
        ctx.ledger.awaiting_insertion['q'] = SimpleNamespace(transfer_count=0, lane_id='b_0')
        ctx.routes['q'] = ['a', 'b']
    ctx.now = lambda: 100
    ctx._index = lambda v: 0
    ctx.t = SimpleNamespace(vehicle=SimpleNamespace(getWaitingTime=lambda v: wait,
        getLaneChangeState=lambda v,d: (0,0), getLateralSpeed=lambda v: 0,
        getTypeID=lambda v:'DEFAULT_VEHTYPE', getParameter=lambda *args:'0',
        getStopState=lambda v:0,
        getActionStepLength=lambda v: 1, getLaneIndex=lambda v:0),
        simulation=SimpleNamespace(getDeltaT=lambda: 1),edge=SimpleNamespace(getLaneNumber=lambda e:1))
    return ctx


@pytest.mark.parametrize('wait,depart,incoming,blocked', [
    (0, 200, False, False), (1, 200, False, True),
    (0, 99, False, True), (0, 100, False, True),
    (0, 200, True, True),
])
def test_planner_pins_state_that_public_api_cannot_restore(wait, depart, incoming, blocked):
    ctx = context(wait, depart, incoming)
    assert ('a' in ctx._state_blockers()) == blocked


@pytest.mark.parametrize('lanes,blocked', [(1,False),(2,True)])
def test_unknown_lane_change_state_only_allowed_when_neighbor_is_absent(lanes,blocked):
    ctx = context()
    ctx.t.vehicle.getLaneChangeState = lambda v,d: (1<<30,1<<30)
    ctx.t.edge.getLaneNumber = lambda e: lanes
    assert ('a' in ctx._state_blockers()) == blocked


def test_forced_transaction_cannot_bypass_waiting_state_gate():
    ctx = context(wait=299)
    with pytest.raises(RuntimeError, match='waiting'):
        ctx.preflight_region(dict(group='a', source=0, target=1),
                             dict(active=[], future=[], incoming=[]), {'a': 1, 'b': 1})
    assert ctx.t.vehicle.getWaitingTime('v') == 299


def test_reached_stop_state_is_not_reconstructed_by_active_migration():
    ctx = context()
    ctx.t.vehicle.getStopState = lambda v: 1
    assert 'a' in ctx._state_blockers()


def test_retained_reached_guard_is_pinned_when_a_neighbor_changes_owner():
    ctx = context()
    ctx.future.clear()
    ctx.ends={'v':1}
    ctx.guards={'v':(1,'a_0','a',0,99.9)}
    ctx.t.vehicle.getStopState=lambda v:1
    ctx.t.vehicle.getTeleportingIDList=lambda:[]
    ctx.t.vehicle.getRoadID=lambda v:'a'
    ctx._safe_boundary=lambda *args:None
    with pytest.raises(RuntimeError,match='Reached guard'):
        ctx.preflight_region(dict(group='b',source=1,target=0),
                             dict(active=[],future=[],incoming=[]), {'a':0,'b':0})


@pytest.mark.parametrize('state,lateral,action_step,blocked', [
    (0,0,1,False), (1,0,1,False), (2|8,0,1,True),
    (1<<16,0,1,True), (0,.2,1,True), (0,0,2,True),
])
def test_native_lane_change_or_action_history_is_not_silently_reset(state,lateral,action_step,blocked):
    ctx = context()
    ctx.t.vehicle.getLaneChangeState = lambda v,d: (state,state)
    ctx.t.vehicle.getLateralSpeed = lambda v: lateral
    ctx.t.vehicle.getActionStepLength = lambda v: action_step
    assert ('a' in ctx._state_blockers()) == blocked


def test_future_demand_is_migratable_before_its_departure_not_after():
    ctx = context(depart=200)
    ctx.active.clear()
    assert not ctx._state_blockers()
    ctx.now = lambda: 201
    assert 'a' in ctx._state_blockers()


def test_moving_source_onto_existing_queue_is_rejected_before_mutation():
    ctx = context()
    ctx.rank = 1
    ctx.active.clear()
    ctx.future.clear()
    ctx.ledger.awaiting_insertion['v'] = SimpleNamespace(transfer_count=1, lane_id='a_0')
    assert 'a' in ctx._state_blockers({'a': 1, 'b': 1})
    # The reverse co-location keeps the physical source and can discard the
    # redundant destination queue only after a successful global commit.
    assert not ctx._state_blockers({'a': 0, 'b': 0})


def test_lane_change_history_is_restored_after_physical_move_and_verified():
    ctx = runtime.RegionRuntime.__new__(runtime.RegionRuntime)
    state = dict(zip(runtime.LANE_CHANGE_HISTORY, ('.234567891234', '.345678912345', '17.891234567891')))
    native = {key: '0' for key in state}
    calls = []
    def set_parameter(vid, key, value):
        calls.append((key, value))
        native[key] = value
    ctx.t = SimpleNamespace(vehicle=SimpleNamespace(
        getParameter=lambda vid, key: native[key], setParameter=set_parameter))
    ctx._restore_lane_change('v', state)
    assert native == state
    assert len(calls) == 3
    ctx.t.vehicle.setParameter = lambda *args: None
    native[next(iter(native))] = '0'
    with pytest.raises(RuntimeError, match='history'):
        ctx._restore_lane_change('v', state)


def test_lane_change_model_without_restorable_history_is_pinned():
    ctx = context()
    ctx.t.vehicle.getParameter = lambda *args: (_ for _ in ()).throw(RuntimeError('unsupported model'))
    assert ctx._lane_change_history('v') is None
    assert 'a' in ctx._state_blockers()


@pytest.mark.parametrize('compute,cost,expected', [
    ([.010, .010], .001, False), ([.001, 0], .020, False),
    ([.100, .010], .020, True), ([.010, 0], 0, True),
])
def test_rebalance_must_amortize_controller_cost(compute, cost, expected):
    assert runtime.rebalance_worth_checking(compute, cost, 8) == expected


def test_variance_improvement_without_critical_rank_relief_is_not_profitable():
    from parallel_sumo_open.ownership import plan_region_moves
    directory=RegionDirectory({'hot':['h'],'warm':['w'],'part':['p']},
                              {'hot':0,'warm':1,'part':1},3)
    states=[dict(rank=0,compute_seconds=.1,groups={'hot':dict(active_work=100,blocked=True)}),
            dict(rank=1,compute_seconds=.06,groups={'warm':dict(active_work=40), 'part':dict(active_work=20)}),
            dict(rank=2,compute_seconds=0,groups={})]
    assert plan_region_moves(directory,states)  # variance alone admits a move
    assert not plan_region_moves(directory,states,minimum_wall_saving_seconds=0)


def test_migration_must_pay_for_itself_within_residence_window():
    from parallel_sumo_open.ownership import plan_region_moves
    directory=RegionDirectory({'a':['a'],'b':['b']},{'a':0,'b':0},2)
    states=[dict(rank=0,compute_seconds=.1,groups={'a':dict(active_work=60),'b':dict(active_work=40)}),
            dict(rank=1,compute_seconds=0,groups={})]
    assert plan_region_moves(directory,states,minimum_wall_saving_seconds=.03)
    assert not plan_region_moves(directory,states,minimum_wall_saving_seconds=.05)
