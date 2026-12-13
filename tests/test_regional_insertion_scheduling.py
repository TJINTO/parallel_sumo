"""Real native insertion checks for mixed physical and virtual handoffs."""
from pathlib import Path
import shutil
import subprocess
from xml.etree import ElementTree as ET

import pytest

from parallel_sumo_open import simulation as sim
from parallel_sumo_open.transfer import IncomingTransfer,PendingTransfer,TransferLedger,confirm_incoming_insertions


@pytest.fixture
def target_configuration(tmp_path):
    if not shutil.which('netconvert'):
        pytest.skip('netconvert required')
    (tmp_path/'n.xml').write_text('<nodes><node id="a" x="0" y="0"/><node id="b" x="100" y="0"/><node id="c" x="1000" y="0"/></nodes>')
    (tmp_path/'e.xml').write_text('<edges><edge id="b" from="a" to="b" speed="20" numLanes="2"/><edge id="c" from="b" to="c" speed="20" numLanes="2"/></edges>')
    subprocess.run(['netconvert','-n',str(tmp_path/'n.xml'),'-e',str(tmp_path/'e.xml'),'-o',str(tmp_path/'net.xml')],
                   check=True,capture_output=True)
    cfg=tmp_path/'target.sumocfg'
    cfg.write_text('<configuration><input><net-file value="net.xml"/></input><time><step-length value="1"/></time></configuration>')
    return cfg


@pytest.mark.parametrize('mode',['persistent_regions','neighbor_sync'])
def test_free_handoff_uses_real_space_after_position_zero_refusal(target_configuration,monkeypatch,mode):
    def native_case(*args):
        t=sim.traci
        t.route.add('r',['b','c'])
        t.vehicle.add('blocker','r',typeID='fixed',depart='now',departLane='0',departPos='1',departSpeed='0')
        t.vehicle.setStop('blocker','b',pos=1,laneIndex=0,duration=10000)
        t.simulationStep()
        t.vehicle.add('A','r',typeID='fixed',depart='now',departLane='0',departPos='0',departSpeed='max')
        target=TransferLedger()
        source=TransferLedger(source_holds={'A','B'})
        for vid in ('A','B'):
            source.outbound_pending[vid]=PendingTransfer(vid,vid,0,1,1,'upstream_0',99,10,['b','c'],1.5)
        target.awaiting_insertion['A']=IncomingTransfer('A','A',0,1,1,'upstream_0',99,10,['b','c'])
        t.simulationStep()
        assert confirm_incoming_insertions(target,t)==[]
        t.vehicle.add('B','r',typeID='fixed',depart='now',departLane='best',departPos='free',departSpeed='max')
        t.vehicle.setStop('B','b',pos=99.9,laneIndex=0,duration=10000)
        target.awaiting_insertion['B']=IncomingTransfer('B','B',0,1,1,'upstream_0',99,10,['b','c'])
        t.vehicle.add('C','r',typeID='fixed',depart='now',departLane='allowed',departPos='0',departSpeed='max')
        t.vehicle.setStop('C','b',pos=99.9,laneIndex=1,duration=10000)
        assert 'B' not in t.simulation.getDepartedIDList()  # add is not actual insertion
        assert 'B' not in target.applied_transfers
        assert source.source_holds=={'A','B'}
        t.simulationStep()
        active=set(t.vehicle.getIDList())
        assert t.vehicle.getLaneID('C')=='b_1'  # another lane stays usable
        confirmed=confirm_incoming_insertions(target,t)
        if mode=='persistent_regions':
            assert 'B' in active, 'Free handoff was skipped behind a different position-zero failure'
            assert [row.vehicle_id for row in confirmed]==['B']
            assert t.vehicle.getLaneID('B')=='b_0'
            rear_gap=t.vehicle.getLanePosition('B')-t.vehicle.getLength('B')-t.vehicle.getLanePosition('blocker')
            assert rear_gap>=t.vehicle.getMinGap('blocker')
            sim._drain_acknowledged_transfers(source,[row.transfer_id for row in confirmed])
            assert source.source_holds=={'A'} and set(source.outbound_pending)=={'A'}
            assert set(t.simulation.getPendingVehicles())=={'A'}
        else:
            assert 'B' not in active and confirmed==[]
            assert set(t.simulation.getPendingVehicles())=={'A','B'}
        assert 'A' not in active and 'A' in target.awaiting_insertion
        assert not t.simulation.getCollidingVehiclesIDList()
        assert confirm_incoming_insertions(target,t)==[]
        return 0

    monkeypatch.setattr(sim,'RUNTIME_MODE',mode)
    monkeypatch.setattr(sim,'_run_persistent_regions',native_case)
    monkeypatch.setattr(sim,'_run_neighbor_simulation',native_case)
    fixed=ET.fromstring('<vType id="fixed" sigma="0" speedFactor="1" speedDev="0"/>')
    assert sim.run_simulation({}, {}, {}, str(target_configuration), {},0,None,vehicle_types=[fixed])==0
