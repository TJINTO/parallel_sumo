import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from parallel_sumo_open.config import ProjectConfig
from parallel_sumo_open.workflow import prepare_session


@pytest.mark.parametrize("fail_prepare", ["none", "prepare", "activate"])
@pytest.mark.parametrize("scenario", ["active_future", "teleport", "tiny_connector", "native_timeout", "merge_downstream", "merge_upstream", "queued_third_rank"])
def test_region_moves_active_future_and_routes_later_inflow(tmp_path, fail_prepare, scenario, no_trajectory=False):
    if not shutil.which("mpiexec") or not shutil.which("netconvert"):
        pytest.skip("SUMO and MPI required")
    positions=[0,800,800.27,1600.27,2400.27] if scenario=='tiny_connector' else list(range(0,4000,800))
    (tmp_path / "n.xml").write_text('<nodes>' + ''.join(
        f'<node id="n{i}" x="{x}" y="0"/>' for i,x in enumerate(positions)) + '</nodes>')
    (tmp_path / "e.xml").write_text('<edges>' + ''.join(
        f'<edge id="{e}" from="n{i}" to="n{i+1}" speed="20"/>'
        for i, e in enumerate("abcd")) + '</edges>')
    subprocess.run(['netconvert', '-n', str(tmp_path/'n.xml'), '-e', str(tmp_path/'e.xml'),
                    '-o', str(tmp_path/'net.xml')], check=True, capture_output=True)
    route = '<route edges="a b c d"/>'
    simple=scenario in ('active_future','teleport','tiny_connector')
    blocker = '' if simple else '<vehicle id="blocker" type="fixed" depart="0"><route edges="b"/></vehicle>'
    (tmp_path/'demand.xml').write_text('<routes><vType id="fixed" sigma="0" speedFactor="1"/>' +
        blocker+
        ''.join(f'<vehicle id="{v}" type="fixed" depart="{t}">{route}</vehicle>'
                for v,t in [('active',0),('future',200),('later',240)]) + '</routes>')
    ranks=3 if scenario=='queued_third_rank' else 2
    meta = prepare_session(ProjectConfig('regions', tmp_path/'net.xml', tmp_path/'demand.xml', ranks, tmp_path/'runs'))
    sub = meta.session_dir/'sub_net_files'
    initial = dict(a=0,b=0,c=0,d=1) if simple else dict(a=0,b=1,c=1,d=1)
    if scenario=='native_hidden':
        initial=dict(a=0,b=0,c=0,d=0)
    if scenario=='tiny_connector':
        initial=dict(a=0,b=0,c=1,d=1)
    (sub/'partition_0_edges_1.txt').write_text(''.join(e+'\n' for e in 'abcd' if initial[e]==0))
    (sub/'partition_1_edges_1.txt').write_text(''.join(e+'\n' for e in 'abcd' if initial[e]==1))
    if ranks==3:
        (sub/'partition_2_edges_1.txt').write_text('')
    directory = tmp_path/'directory.json'
    directory.write_text(json.dumps(dict(groups={e:[e] for e in 'abcd'}, hosts=initial)))
    schedule = tmp_path/'plan.json'
    move = dict(step=16.5,edge='a',target=1) if simple else dict(
        step=64.5,edge='b' if scenario in ('merge_downstream','queued_third_rank') else 'a',
        target=2 if scenario=='queued_third_rank' else 0 if scenario=='merge_downstream' else 1)
    if scenario in ('tiny_connector','native_timeout','native_free'):
        move=dict(step=16.5,edge='d',target=0)
    if scenario=='native_hidden':
        move=dict(step=64.5,edge='c',target=1)
    schedule.write_text(json.dumps([move]))
    env = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[1]/'src'),
               PARALLEL_SUMO_RUNTIME_MODE='persistent_regions', PARALLEL_SUMO_ENABLE_REBALANCE='1',
               PARALLEL_SUMO_REGION_DIRECTORY=str(directory), PARALLEL_SUMO_REGION_PLAN=str(schedule),
               REGION_FAIL=fail_prepare, REGION_TELEPORT='1' if scenario=='teleport' else '0',
               REGION_BLOCK_UNTIL='600' if scenario in ('native_timeout','native_free') else '120',
               PARALLEL_SUMO_REGION_NATIVE_FREE_INSERTION='0' if scenario=='native_timeout' else '1',
               REGION_HIDDEN='1' if scenario=='native_hidden' else '0',
               REGION_NO_TRAJECTORY='1' if no_trajectory else '0')
    proc = subprocess.run(['mpiexec','-n',str(ranks),sys.executable,'-m','mpi4py',str(Path(__file__).resolve()),
         '--session-path',str(meta.session_dir),'--detailed-route-file',str(meta.route_file),
         '--simulation-csv-file',str(meta.output_csv_path)], cwd=meta.session_dir,env=env,
         capture_output=True,text=True,timeout=60)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    rows = [json.loads((meta.session_dir/f'region-audit-{r}.json').read_text()) for r in range(ranks)]
    expected = sorted(['active','future','later']+([] if simple else ['blocker']))
    assert sorted(x for row in rows for x in row['arrivals']) == expected
    assert sorted(x[0] for row in rows for x in row['departures']) == expected
    # Existing insertion queues/native waiting must stay on their engine;
    # reconstructing them would reset FIFO and the native teleport clock.
    success=fail_prepare=='none' and scenario not in ('native_hidden','merge_downstream','merge_upstream','queued_third_rank')
    assert rows[0]['commits'] == rows[1]['commits'] == int(success)
    assert rows[0]['rollbacks'] == rows[1]['rollbacks'] == int(not success)
    if fail_prepare=='none' and scenario=='active_future':
        assert {v:r for r,row in enumerate(rows) for v,t in row['departures']} == dict(active=0,future=1,later=1)
        assert rows[1]['received_active'] == 1 and rows[1]['received_future'] == 2
        assert rows[1]['lane_change_verified'] == 1
    if scenario in ('merge_downstream','queued_third_rank'):
        assert all(row['queued_in_bundle']==1 for row in rows)
    if scenario=='merge_upstream':
        assert rows[0]['held_in_bundle'] == rows[1]['held_in_bundle'] == 1
    assert all(row['time_unchanged'] for row in rows)
    assert all(row['tiny_boundaries']==0 for row in rows)
    if scenario=='teleport':
        assert sum(row['teleport_recoveries'] for row in rows)==1
    if scenario=='native_timeout':
        assert sum(row['wait_recoveries'] for row in rows)>0
        assert any(row['virtual_pending_seen'] for row in rows)
        assert any(row['follower_request_while_virtual'] for row in rows)
        assert min(t for row in rows for v,t in row['transfer_insertions'] if v=='active')>=600
    if scenario=='native_hidden':
        assert all('Native teleport' in row['last_reason'] for row in rows)
    if scenario=='native_free':
        insertion=min(t for row in rows for v,t in row['transfer_insertions'] if v=='active')
        assert 300<insertion<600
        assert any(v=='active' and t==insertion and p>=7.5 for row in rows for v,t,p in row['transfer_poses'])
        assert sum(row['free_upgrades'] for row in rows)>0


def test_native_timeout_without_trajectory(tmp_path):
    test_region_moves_active_future_and_routes_later_inflow(tmp_path,'none','native_timeout',True)


def test_native_hidden_teleport_prevents_future_ownership_migration(tmp_path):
    test_region_moves_active_future_and_routes_later_inflow(tmp_path,'none','native_hidden',True)


def test_native_virtual_insertion_uses_real_safe_space_and_then_acks(tmp_path):
    test_region_moves_active_future_and_routes_later_inflow(tmp_path,'none','native_free',True)


@pytest.mark.parametrize('scenario, failure', [
    ('active_future', 'none'),
    ('active_future', 'activate'),
    ('native_free', 'none'),
    ('queued_third_rank', 'none'),
])
def test_no_trajectory_keeps_native_events_and_migration_outcomes(tmp_path, scenario, failure):
    audits = []
    for no_trajectory in (False, True):
        directory = tmp_path / ('fast' if no_trajectory else 'full')
        directory.mkdir()
        test_region_moves_active_future_and_routes_later_inflow(
            directory, failure, scenario, no_trajectory)
        files = sorted((directory / 'runs').rglob('region-audit-*.json'))
        assert len(files) == (3 if scenario == 'queued_third_rank' else 2)
        audits.append([json.loads(path.read_text()) for path in files])
    assert audits[0] == audits[1]


@pytest.mark.parametrize('no_trajectory',[False,True])
def test_albany_200_persistent_ownership(tmp_path,no_trajectory):
    network=os.environ.get('PARALLEL_SUMO_TEST_ALBANY_NET')
    if not network or not shutil.which('mpiexec'):
        pytest.skip('Albany network and MPI required')
    routes=Path(__file__).resolve().parents[1]/'benchmarks/routes_200.rou.xml'
    meta=prepare_session(ProjectConfig('albany_regions',Path(network),routes,2,tmp_path))
    env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1]/'src'),
        PARALLEL_SUMO_RUNTIME_MODE='persistent_regions',PARALLEL_SUMO_ENABLE_REBALANCE='1',
        PARALLEL_SUMO_REGION_INTERVAL='16',PARALLEL_SUMO_REGION_WARMUP='8',
        REGION_FAIL='none',REGION_TELEPORT='0',REGION_NO_TRAJECTORY='1' if no_trajectory else '0')
    proc=subprocess.run(['mpiexec','-n','2',sys.executable,'-m','mpi4py',str(Path(__file__).resolve()),
        '--session-path',str(meta.session_dir),'--detailed-route-file',str(meta.route_file),
        '--simulation-csv-file',str(meta.output_csv_path)],cwd=meta.session_dir,env=env,
        capture_output=True,text=True,timeout=60)
    assert proc.returncode==0,proc.stdout+proc.stderr
    rows=[json.loads((meta.session_dir/f'region-audit-{r}.json').read_text()) for r in range(2)]
    import xml.etree.ElementTree as ET
    expected=sorted(v.get('id') for v in ET.parse(routes).getroot().findall('vehicle'))
    assert len(expected)==200
    assert sorted(v for row in rows for v in row['arrivals'])==expected
    assert sorted(v for row in rows for v,t in row['departures'])==expected
    assert all(row['time_unchanged'] for row in rows)


if __name__ == '__main__':
    import faulthandler
    faulthandler.enable()
    from mpi4py import MPI
    from parallel_sumo_open import simulation, worker, regional_runtime
    events = dict(arrivals=[],departures=[],commits=0,rollbacks=0,received_active=0,received_future=0,time_unchanged=True,queued_in_bundle=0,held_in_bundle=0,teleport_recoveries=0,tiny_boundaries=0,wait_recoveries=0,virtual_pending_seen=False,transfer_insertions=[],follower_request_while_virtual=False,last_reason='',transfer_poses=[],free_upgrades=0,lane_change_verified=0)
    def observe(snapshots,routes,counts,owners,rank,ledger,step,arrived,last):
        events['teleport_recoveries']=ledger.rebalance_stats.get('teleport_boundary_recoveries',0)
        events['wait_recoveries']=ledger.rebalance_stats.get('boundary_wait_recoveries',0)
        events['free_upgrades']=ledger.rebalance_stats.get('native_free_queue_upgrades',0)
        events['virtual_pending_seen'] |= 'active' in ledger.outbound_pending and 'active' not in simulation.traci.vehicle.getIDList()
        events['follower_request_while_virtual'] |= 'active' in ledger.outbound_pending and 'active' not in ledger.source_holds and 'future' in ledger.outbound_pending
        events['tiny_boundaries']+=sum(simulation.traci.lane.getLength(lane)<15 for lane in ledger.boundary_lanes.values())
        if os.environ.get('REGION_HIDDEN')=='1' and simulation.traci.simulation.getTime() in (2,120):
            simulation.traci.lane.setDisallowed('b_0',['passenger'] if simulation.traci.simulation.getTime()==2 else [])
        planned=os.environ.get('REGION_BLOCK_UNTIL')=='600' or os.environ.get('REGION_HIDDEN')=='1'
        if planned and 'blocker' in simulation.traci.simulation.getDepartedIDList():
            simulation.traci.vehicle.setStop('blocker','b',pos=1,laneIndex=0,duration=float(os.environ.get('REGION_BLOCK_UNTIL','120')))
        if 'blocker' in simulation.traci.vehicle.getIDList() and not planned:
            simulation.traci.vehicle.setSpeed('blocker', 0 if step<float(os.environ.get('REGION_BLOCK_UNTIL','120')) else -1)
        events['arrivals'].extend(arrived)
        for v in simulation.traci.simulation.getDepartedIDList():
            if v not in ledger.rebalance_departed and ledger.segment_route_offsets.get(v,counts.get(v,0))==0:
                events['departures'].append((v,simulation.traci.simulation.getTime()))
            elif v not in ledger.rebalance_departed:
                events['transfer_insertions'].append((v,simulation.traci.simulation.getTime()))
                events['transfer_poses'].append((v,simulation.traci.simulation.getTime(),simulation.traci.vehicle.getLanePosition(v)))
    def migration(outcome,ctx):
        events['last_reason']=outcome.reason or ''
        events['queued_in_bundle'] += len(outcome.bundle['incoming'])
        events['held_in_bundle'] += sum(bool(row['pending']) for row in outcome.bundle['active'])
        events['commits'] += int(outcome.committed)
        events['rollbacks'] += int(not outcome.committed)
        if outcome.committed and ctx.rank==outcome.move['target']:
            events['received_active'] += len(outcome.bundle['active'])
            events['received_future'] += len(outcome.bundle['future'])
            for row in outcome.bundle['active']:
                assert all(abs(float(ctx.t.vehicle.getParameter(row['vehicle_id'],key))-float(value))<1e-10
                           for key,value in row['lane_change_history'].items())
                events['lane_change_verified'] += 1
        events['time_unchanged'] &= ctx.now()==ctx.step+0.5
    simulation._observe_region_tick=observe
    simulation._observe_region_migration=migration
    if os.environ.get('REGION_HIDDEN')=='1':
        start=simulation.traci.start
        def start_hidden(command,*args,**kwargs):
            return start([*command,'--time-to-teleport','5'],*args,**kwargs)
        simulation.traci.start=start_hidden
    if os.environ.get('REGION_NO_TRAJECTORY')=='1':
        original_run=worker.run_simulation
        def no_trajectory(*args,**kwargs):
            kwargs['row_sink']=None
            return original_run(*args,**kwargs)
        worker.run_simulation=no_trajectory
    if os.environ['REGION_TELEPORT']=='1':
        starting=simulation.traci.simulation.getStartingTeleportIDList
        injected=False
        def inject_teleport():
            global injected
            result=starting()
            if not injected and simulation.traci.simulation.getTime()==30 and 'active' in simulation.traci.vehicle.getIDList():
                injected=True
                return tuple(result)+('active',)
            # Remain observable to every reader during this single SUMO tick.
            if injected and simulation.traci.simulation.getTime()==30:
                return tuple(result)+('active',)
            return result
        simulation.traci.simulation.getStartingTeleportIDList=inject_teleport
    if os.environ['REGION_FAIL']!='none':
        stage=os.environ['REGION_FAIL']+'_region'
        prepare=getattr(regional_runtime.RegionRuntime,stage)
        def fail(self,*args):
            result=prepare(self,*args)
            if self.rank==args[0]['target']:
                raise RuntimeError('injected '+stage+' failure')
            return result
        setattr(regional_runtime.RegionRuntime,stage,fail)
    worker.main()
    Path(f'region-audit-{MPI.COMM_WORLD.rank}.json').write_text(json.dumps(events))
