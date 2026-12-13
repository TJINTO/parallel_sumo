"""Actual SUMO regressions for state that add/moveTo cannot reconstruct."""
from contextlib import contextmanager
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import pytest

from parallel_sumo_open import regional_runtime as runtime
from parallel_sumo_open.ownership import RegionDirectory
from parallel_sumo_open.transfer import TransferLedger


@pytest.fixture
def native_network(tmp_path):
    if not shutil.which('netconvert'):
        pytest.skip('netconvert required')
    (tmp_path/'nodes.xml').write_text('<nodes><node id="x" x="0" y="0"/><node id="y" x="1000" y="0"/></nodes>')
    (tmp_path/'edges.xml').write_text('<edges><edge id="a" from="x" to="y" numLanes="2" speed="20"/></edges>')
    network=tmp_path/'net.xml'
    subprocess.run(['netconvert','-n',str(tmp_path/'nodes.xml'),'-e',str(tmp_path/'edges.xml'),
                    '-o',str(network)],check=True,capture_output=True)
    return network


@contextmanager
def engine(network):
    import libsumo as t
    t.start(['sumo','-n',str(network),'--no-step-log','true','--no-warnings',
             '--time-to-teleport','-1','--precision','12'])
    try:
        t.route.add('route',['a'])
        yield t
    finally:
        t.close()


def test_actual_activation_restores_nonzero_lane_history_after_move_to(native_network):
    with engine(native_network) as t:
        t.vehicle.add('v','route',depart='0',departLane='1',departSpeed='10')
        t.simulationStep()
        ctx=runtime.RegionRuntime.__new__(runtime.RegionRuntime)
        ctx.t=t
        ctx.rank=1
        ctx.routes={'v':['a']}
        ctx.base={}
        ctx.hold_wait={}
        ctx.ledger=TransferLedger()
        ctx.future=set()
        ctx.active={'v'}
        ctx.undo=dict(changed={},reused={},target_active=[])
        ctx._guard=lambda *args:None
        ctx.verify_projection=lambda *args,**kwargs:None
        seed=dict(zip(runtime.LANE_CHANGE_HISTORY,('0.234567891234','0.345678912345','17.891234567891')))
        for key,value in seed.items():
            t.vehicle.setParameter('v',key,value)
        row=ctx._record('v')
        assert row['lane_change_history']==seed
        t.vehicle.moveTo('v','a_0',100)
        assert all(float(t.vehicle.getParameter('v',key))==0 for key in seed)
        ctx.activate_region(dict(source=0,target=1),dict(active=[row],future=[],incoming=[]),{},None)
        assert ctx._lane_change_history('v')==seed
        # Smoke check that the restored engine remains usable for stepping;
        # this does not claim next-step equivalence of hidden LC/CF state.
        t.simulationStep()
        assert t.vehicle.getRoadID('v')=='a'


def test_rejected_queue_migration_preserves_real_insertion_order_and_delay(native_network):
    def run(reject_move):
        with engine(native_network) as t:
            t.vehicle.add('blocker','route',depart='0',departLane='0')
            t.simulationStep()
            t.vehicle.moveTo('blocker','a_0',1)
            t.vehicle.setSpeed('blocker',0)
            for vid,depart in [('old','1'),('new','3')]:
                t.vehicle.add(vid,'route',depart=depart,departLane='0')
            for _ in range(9):
                t.simulationStep()
            assert not {'old','new'} & set(t.vehicle.getIDList())
            if reject_move:
                ctx=runtime.RegionRuntime.__new__(runtime.RegionRuntime)
                ctx.t=t
                ctx.rank=0
                ctx.now=t.simulation.getTime
                ctx.directory=RegionDirectory({'a':['a']},{'a':0},2)
                ctx.active=set()
                ctx.future={'old','new'}
                ctx.routes={v:['a'] for v in ctx.future}
                ctx.departures={'old':'1','new':'3'}
                ctx.ledger=TransferLedger()
                ctx.counts={}
                with pytest.raises(RuntimeError,match='queue priority'):
                    ctx.preflight_region(dict(group='a',source=0,target=1),
                                         dict(active=[],future=[],incoming=[]),{'a':1})
            t.vehicle.remove('blocker')
            departed=[]
            for _ in range(15):
                t.simulationStep()
                departed.extend((v,t.simulation.getTime(),t.vehicle.getDepartDelay(v))
                                for v in t.simulation.getDepartedIDList() if v in ('old','new'))
            return departed
    baseline=run(False)
    assert [v for v,_,_ in baseline]==['old','new']
    assert run(True)==baseline
