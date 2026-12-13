import pytest

from parallel_sumo_open import regional_runtime as runtime


class Comm:
    def __init__(self, rows):
        self.rows=rows
        self.sent=None

    def allgather(self,row):
        self.sent=row
        return self.rows


def test_collective_batch_preserves_source_order_and_destination_filter():
    comm=Comm([(17,1,{2:['a'],1:['ignore']}),(17,1,{}),(17,1,{2:['b','c']})])
    assert runtime.exchange_region_batches(comm,2,{0:['out']},17,1)==['a','b','c']
    assert comm.sent==(17,1,{0:['out']})


@pytest.mark.parametrize('tick,phase', [(16,1),(17,2)])
def test_collective_batch_rejects_clock_or_phase_mismatch(tick,phase):
    with pytest.raises(RuntimeError,match='phase'):
        runtime.exchange_region_batches(Comm([(tick,phase,{})]),0,{},17,1)


def test_virtual_teleport_pending_stays_virtual_when_destination_moves():
    from parallel_sumo_open.ownership import RegionDirectory
    from parallel_sumo_open.transfer import TransferLedger,PendingTransfer
    ctx=runtime.RegionRuntime.__new__(runtime.RegionRuntime)
    ctx.directory=RegionDirectory({'a':['a'],'b':['b'],'c':['c']},{'a':0,'b':1,'c':2},3)
    move=dict(group='b',source=1,target=2)
    ctx.directory.commit([move],0)
    ctx.owners={'a':0,'b':1,'c':2}
    ctx.routes={'v':['a','b','c']}
    ctx.active=set()
    ctx.ledger=TransferLedger()
    ctx.ledger.outbound_pending['v']=PendingTransfer('tid','v',0,1,1,'a_0',9,0,['b','c'],1)
    ctx.applied_by_group={}
    ctx.finish_region(move,{'applied':[]},ctx.directory.hosts)
    assert ctx.ledger.outbound_pending['v'].to_rank==2
    assert 'v' not in ctx.ledger.source_holds


def test_readonly_rejection_preserves_untouched_incoming_queue():
    from types import SimpleNamespace
    from parallel_sumo_open.transfer import TransferLedger
    ctx=runtime.RegionRuntime.__new__(runtime.RegionRuntime)
    ctx.rank=1
    ctx.t=SimpleNamespace(vehicle=SimpleNamespace(getLoadedIDList=lambda:['v'],getIDList=lambda:[]))
    row=dict(vehicle_id='v',index=1,speed_factor=1,type_id='DEFAULT_VEHTYPE')
    ctx.undo=dict(created=[],reused={'v':row},reused_touched=set(),changed={},counts={'v':1})
    ctx.future=set()
    ctx.base={'v':1}
    ctx.counts={'v':1}
    ctx.ledger=TransferLedger()
    ctx.ledger.awaiting_insertion['v']=None
    changed=[]
    ctx._remove=lambda *args:changed.append('remove')
    ctx._add=lambda *args,**kwargs:changed.append('add')
    ctx._guard=lambda *args:None
    ctx.verify_projection=lambda *args:None
    ctx.directory=SimpleNamespace(hosts={})
    ctx.rollback_region(dict(source=0,target=1),{},None,None)
    assert changed==[]


@pytest.mark.parametrize('departed,alive,expected',[([],False,()),(['v'],False,('v',)),(['v'],True,())])
def test_arrival_filter_distinguishes_removed_and_reinserted_lifetimes(departed,alive,expected):
    from types import SimpleNamespace
    from parallel_sumo_open.transfer import TransferLedger
    ctx=runtime.RegionRuntime.__new__(runtime.RegionRuntime)
    ctx.now=lambda:5
    ctx.synthetic_removals={'v':5}
    ctx.active={'v'} if alive else set()
    ctx.ledger=TransferLedger()
    ctx.t=SimpleNamespace(simulation=SimpleNamespace(getDepartedIDList=lambda:departed))
    assert ctx.filter_arrivals(('v',))==expected


def test_delayed_old_arrival_cannot_hide_a_recreated_live_vehicle():
    from types import SimpleNamespace
    from parallel_sumo_open.transfer import TransferLedger
    ctx=runtime.RegionRuntime.__new__(runtime.RegionRuntime)
    ctx.now=lambda:10
    ctx.active=set()  # Old-lifetime arrival removed this ID from event cache.
    ctx.future={'v','scheduled'}
    ctx.synthetic_removals={}  # More than one tick after the old removal.
    ctx.ledger=TransferLedger()
    ctx.t=SimpleNamespace(vehicle=SimpleNamespace(getIDList=lambda:['v']),
        simulation=SimpleNamespace(getDepartedIDList=lambda:[]))
    ctx.refresh_active()
    assert ctx.filter_arrivals(('v',))==()
    assert ctx.active=={'v'}
    assert ctx.future=={'scheduled'}


@pytest.mark.parametrize('timeout,elapsed,moving,evacuated',[(300,301,False,True),(300,299,False,False),(-1,500,False,False),(300,301,True,False)])
def test_boundary_wait_timeout_never_acknowledges_queued_target(timeout,elapsed,moving,evacuated):
    from types import SimpleNamespace
    from parallel_sumo_open.transfer import TransferLedger,PendingTransfer
    ctx=runtime.RegionRuntime.__new__(runtime.RegionRuntime)
    ctx.now=lambda:400
    ctx.wait_timeout=timeout
    ctx.native_free_insertion=True
    ctx.virtualize_requests=set()
    ctx.hold_wait={'v':400-elapsed}
    ctx.active={'v'}
    ctx.ledger=TransferLedger()
    ctx.stats={}
    ctx.ledger.source_holds.add('v')
    pending=PendingTransfer('tid','v',0,1,1,'a_0',99,0,['b'],1)
    ctx.ledger.outbound_pending['v']=pending
    ctx.t=SimpleNamespace(vehicle=SimpleNamespace(getSpeed=lambda v:1 if moving else 0))
    removed=[]
    def remove(v):
        removed.append(v)
        ctx.active.discard(v)
        ctx.ledger.source_holds.discard(v)
    ctx._remove=remove
    ctx.recover_boundary_waits()
    assert bool(removed)==evacuated
    assert ctx.ledger.outbound_pending['v']==pending
    assert not ctx.ledger.applied_transfers
    assert bool(ctx.virtualize_requests)==evacuated
    if moving:
        assert 'v' not in ctx.hold_wait


def test_colocated_handoff_clears_its_old_waiting_clock():
    from parallel_sumo_open.ownership import RegionDirectory
    from parallel_sumo_open.transfer import TransferLedger,PendingTransfer
    ctx=runtime.RegionRuntime.__new__(runtime.RegionRuntime)
    ctx.directory=RegionDirectory({'a':['a'],'b':['b'],'c':['c']},{'a':0,'b':1,'c':1},2)
    move=dict(group='b',source=1,target=0)
    ctx.directory.commit([move],0)
    ctx.owners={'a':0,'b':1,'c':1}
    ctx.routes={'v':['a','b','c']}
    ctx.active={'v'}
    ctx.guards={}
    ctx.hold_wait={'v':1}
    ctx.ledger=TransferLedger()
    ctx.ledger.source_holds.add('v')
    ctx.ledger.outbound_pending['v']=PendingTransfer('old','v',0,1,1,'a_0',99,0,['b','c'],1)
    ctx.applied_by_group={}
    ctx.finish_region(move,{'applied':[]},ctx.directory.hosts)
    assert 'v' not in ctx.hold_wait
    assert 'v' not in ctx.ledger.outbound_pending


@pytest.mark.parametrize('base,end,good',[(0,1,True),(0,2,False),(1,2,False)])
def test_transaction_checks_engine_suffix_and_every_retained_guard(base,end,good):
    from types import SimpleNamespace
    from parallel_sumo_open.ownership import RegionDirectory
    ctx=runtime.RegionRuntime.__new__(runtime.RegionRuntime)
    ctx.rank=0
    ctx.routes={'v':['a','b']}
    ctx.base={'v':base}
    ctx.ends={'v':end}
    ctx.guards={'v':(1,'a_0','a',0,99)} if end==1 else {}
    ctx.directory=RegionDirectory({'a':['a'],'b':['b']},{'a':0,'b':1},2)
    ctx._index=lambda v:base
    ctx.t=SimpleNamespace(vehicle=SimpleNamespace(getIDList=lambda:['v'],getRoute=lambda v:['a','b'],getTeleportingIDList=lambda:[]))
    if good:
        ctx.verify_projection(ctx.directory.hosts)
    else:
        with pytest.raises(RuntimeError,match='projection'):
            ctx.verify_projection(ctx.directory.hosts)


def test_hidden_native_teleport_blocks_every_remaining_group_move():
    from types import SimpleNamespace
    from parallel_sumo_open.ownership import RegionDirectory
    from parallel_sumo_open.transfer import TransferLedger
    ctx=runtime.RegionRuntime.__new__(runtime.RegionRuntime)
    ctx.rank=0
    ctx.directory=RegionDirectory({'a':['a'],'b':['b'],'c':['c']},{'a':0,'b':0,'c':0},2)
    ctx.routes={'hidden':['a','b','c']}
    ctx.active=set()  # Native teleport buffer is not in vehicle.getIDList().
    ctx.future=set()
    ctx.counts={'hidden':0}
    ctx.ledger=TransferLedger()
    ctx._index=lambda v:0
    ctx.t=SimpleNamespace(vehicle=SimpleNamespace(getTeleportingIDList=lambda:['hidden']))
    move=dict(group='b',source=0,target=1)
    with pytest.raises(RuntimeError,match='teleport'):
        ctx.preflight_region(move,dict(active=[],future=[],incoming=[]),ctx.directory.preview([move]))


@pytest.mark.parametrize('native_virtual,position,lane',[(False,0,'allowed'),(True,'free','best')])
def test_only_native_virtual_insertions_search_for_safe_free_positions(native_virtual,position,lane):
    from types import SimpleNamespace
    ctx=runtime.RegionRuntime.__new__(runtime.RegionRuntime)
    ctx.options={}
    ctx.routes={'v':['a','b']}
    ctx.base={}
    ctx.counts={}
    ctx.route_cache={}
    ctx.virtual_incoming=set()
    ctx.native_free_insertion=True
    ctx.s=SimpleNamespace(_ensure_route_cached=lambda *args:'route')
    calls=[]
    ctx.t=SimpleNamespace(vehicle=SimpleNamespace(add=lambda *args,**kwargs:calls.append(kwargs)))
    ctx._add('v',1,guard=False,native_virtual=native_virtual)
    assert calls[0]['departPos']==position
    assert calls[0]['departLane']==lane


def test_virtual_queue_upgrade_keeps_ack_deferred_and_is_idempotent():
    from types import SimpleNamespace
    from parallel_sumo_open.transfer import TransferLedger,IncomingTransfer
    ctx=runtime.RegionRuntime.__new__(runtime.RegionRuntime)
    ctx.rank=1
    ctx.directory=SimpleNamespace(epoch=2)
    ctx.virtual_incoming=set()
    ctx.stats={}
    ctx.ledger=TransferLedger()
    incoming=IncomingTransfer('tid','v',0,1,1,'a_0',99,0,['b'])
    ctx.ledger.awaiting_insertion['v']=incoming
    ctx._queued_record=lambda *args:dict(speed_factor=1,type_id='type')
    actions=[]
    ctx._remove=lambda v:actions.append('remove')
    def add(v,i,**kwargs):
        assert i==1 and kwargs['native_virtual']
        actions.append('queue_free')
        ctx.virtual_incoming.add(v)
    ctx._add=add
    control=dict(kind='virtualize',vehicle_id='v',transfer_id='tid',to_rank=1,epoch=2)
    ctx.inbound([control,control])
    assert actions==['remove','queue_free']
    assert ctx.ledger.awaiting_insertion['v']==incoming
    assert not ctx.ledger.applied_transfers


@pytest.mark.parametrize('route,opts,valid',[(['a','b'],{},True),(['a','b'],{'departPos':'0.00','departSpeed':'0'},True),(['a','b'],{'departPos':'base'},True),(['a','b','a'],{},False),(['a','b'],{'departPos':'105','departSpeed':'20'},False),(['a','b'],{'departSpeed':'max'},False)])
def test_experimental_runtime_rejects_unimplemented_guard_departures(route,opts,valid):
    if valid:
        runtime.validate_regional_demand({'v':route},{'v':opts})
    else:
        with pytest.raises(ValueError,match='persistent_regions'):
            runtime.validate_regional_demand({'v':route},{'v':opts})


def test_simultaneous_virtual_controls_have_stable_vehicle_order():
    from types import SimpleNamespace
    from parallel_sumo_open.transfer import TransferLedger,PendingTransfer
    class ReverseSet(set):
        def __iter__(self):
            return iter(['z','a'])
    ctx=runtime.RegionRuntime.__new__(runtime.RegionRuntime)
    ctx.ledger=TransferLedger()
    ctx.directory=SimpleNamespace(epoch=2)
    ctx.teleport_outbound={}
    ctx.virtualize_requests=ReverseSet({'a','z'})
    for v in ('z','a'):
        ctx.ledger.outbound_pending[v]=PendingTransfer(v,v,0,1,1,'a_0',99,0,['b'],1)
    result=ctx.outbound([])
    assert [p['vehicle_id'] for p in result[1]]==['a','z']


def test_region_exports_only_its_own_applied_transfer_tombstones():
    from parallel_sumo_open.ownership import RegionDirectory
    from parallel_sumo_open.transfer import TransferLedger
    ctx=runtime.RegionRuntime.__new__(runtime.RegionRuntime)
    ctx.directory=RegionDirectory({'a':['a'],'b':['b']},{'a':0,'b':0},2)
    ctx.active=set()
    ctx.future=set()
    ctx.ledger=TransferLedger()
    ctx.ledger.applied_transfers={'a-id','unrelated-b-id'}
    ctx.applied_by_group={'a':{'a-id'},'b':{'unrelated-b-id'}}
    bundle=ctx.export_region(dict(group='a',source=0,target=1),{'a':1,'b':0})
    assert bundle['applied']==['a-id']


def test_group_tombstones_remain_indexed_after_ownership_moves():
    from parallel_sumo_open.ownership import RegionDirectory
    from parallel_sumo_open.transfer import TransferLedger
    ctx=runtime.RegionRuntime.__new__(runtime.RegionRuntime)
    ctx.directory=RegionDirectory({'a':['a'],'b':['b']},{'a':1,'b':0},2)
    ctx.owners={'a':0,'b':0}
    ctx.ledger=TransferLedger()
    ctx.applied_by_group={'b':{'b-id'}}
    ctx.finish_region(dict(group='a',source=0,target=1),{'applied':['a-id']},ctx.directory.hosts)
    assert ctx.applied_by_group=={'a':{'a-id'},'b':{'b-id'}}
    assert ctx.ledger.applied_transfers=={'a-id'}
