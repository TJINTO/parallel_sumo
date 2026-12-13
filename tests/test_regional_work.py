import json
from types import SimpleNamespace

import pytest

from parallel_sumo_open.regional_work import RegionWorkModel,FEATURES


def test_occupied_lanes_and_junctions_have_distinct_work_from_vehicle_count():
    model=RegionWorkModel([0,1,0,10,2,3,4,0])
    # Same 20 vehicles: dense single lane versus five active lanes/approaches.
    assert model.cost([20,20,0,1,0,0,0,0])==30
    assert model.cost([20,40,0,5,6,0,0,0])==102
    assert model.cost([0,0,0,0,0,5,2,0])==23


def test_future_inflow_work_uses_same_units_as_physical_work():
    model=RegionWorkModel([1,2,.1,4,3,0,0,5])
    # One free-flow vehicle on a 100m, two-lane edge at10m/s spends30%
    # of its traverse in the30m junction approach and crosses .1 edges/s.
    assert model.free_flow_cost(2,10,4,100)==pytest.approx(model.cost([1,2,10,1,1.2,0,0,.1]))


@pytest.mark.parametrize('values', [[1]*7,[-1]*8,[float('nan')]*8,[float('inf')]*8])
def test_invalid_models_are_rejected_before_loading_vehicles(values):
    with pytest.raises(ValueError):
        RegionWorkModel(values)


def test_model_file_requires_matching_feature_order(tmp_path):
    path=tmp_path/'work.json'
    path.write_text(json.dumps(dict(schema_version=1,feature_names=list(reversed(FEATURES)),coefficients=[1]*8)))
    with pytest.raises(ValueError,match='feature'):
        RegionWorkModel.read(path)
    path.write_text(json.dumps(dict(schema_version=1,feature_names=FEATURES,coefficients=[1]*8)))
    assert RegionWorkModel.read(path).cost([1]*8)==8


def work_context():
    from parallel_sumo_open.regional_runtime import RegionRuntime
    from parallel_sumo_open.ownership import RegionDirectory
    from parallel_sumo_open.transfer import TransferLedger
    ctx=RegionRuntime.__new__(RegionRuntime)
    ctx.rank=0
    ctx.directory=RegionDirectory({'a':['a'],'b':['b']},{'a':0,'b':0},2)
    roads=dict(dense0='a',dense1='a',spread0='b',spread1='b',queued='b',virtual='a')
    lanes=dict(dense0='a_0',dense1='a_0',spread0='b_0',spread1='b_1')
    ctx.active=set(lanes)
    ctx.routes={vid:[edge] for vid,edge in roads.items()}
    ctx.ends={vid:1 for vid in lanes}
    ctx.base={}
    ctx.step=99.5
    ctx.now=lambda:100
    ctx._index=lambda vid:0
    ctx._state_blockers=lambda:{}
    ctx.horizon=300
    ctx.flow_bins={}
    ctx.rejected_until={}
    ctx.edge_lengths={'a':100,'b':100}
    ctx.work_props={'a':(1,0,10),'b':(2,0,10)}
    ctx.work_model=RegionWorkModel([0,1,0,10,0,3,0,0])
    ctx.work_indices={}
    ctx.work_sample_time=0
    ctx.compute_seconds=.1
    ctx.ledger=TransferLedger()
    ctx.ledger.awaiting_insertion['queued']=SimpleNamespace(transfer_count=0)
    ctx.ledger.outbound_pending['virtual']=SimpleNamespace(lane_id='a_0')
    ctx.t=SimpleNamespace(vehicle=SimpleNamespace(getTeleportingIDList=lambda:[],
        getRoadID=lambda v:roads[v],getLaneID=lambda v:lanes[v],
        getLanePosition=lambda v:20,getLength=lambda v:5,getSpeed=lambda v:0,getDecel=lambda v:4.5),
        simulation=SimpleNamespace(getDeltaT=lambda:1,getPendingVehicles=lambda:['queued']))
    return ctx


def test_runtime_counts_occupied_lanes_and_due_queue_instead_of_virtual_cars():
    groups=work_context()._load_state()['groups']
    assert groups['a']['active_work']==12
    assert groups['b']['active_work']==27
    assert groups['b']['future_work']==0
    assert groups['a']['blocked']


def test_observed_old_transitions_do_not_report_work_for_a_group_moved_away():
    from parallel_sumo_open.ownership import RegionDirectory
    from parallel_sumo_open.transfer import TransferLedger
    ctx=work_context()
    ctx.directory=RegionDirectory({'z':['z'],'a':['a'],'b':['b']},{'z':0,'a':1,'b':0},2)
    ctx.active={'spread0'}
    ctx.routes={'spread0':['z','a','b']}
    ctx._index=lambda v:2
    ctx.ends={'spread0':3}
    ctx.work_indices={'spread0':0}
    ctx.work_sample_time=36
    ctx.ledger=TransferLedger()
    ctx.t.simulation.getPendingVehicles=lambda:[]
    groups=ctx._load_state()['groups']
    assert set(groups)=={'b'}


def test_runtime_forecast_keeps_speed_and_junction_degree_in_their_feature_columns(tmp_path):
    from parallel_sumo_open.regional_runtime import RegionRuntime
    network=tmp_path/'net.xml'
    network.write_text('<net><edge id="a" from="x" to="y"><lane/></edge>'
                       '<edge id="b" from="y" to="z"><lane/></edge></net>')
    ctx=RegionRuntime.__new__(RegionRuntime)
    ctx.rank=0
    ctx.directory=SimpleNamespace(edge_to_group={'a':'a','b':'b'},group_for_edge=lambda e:e)
    ctx.routes={'v':['a','b']}
    ctx.departures={'v':'0'}
    ctx.work_model=RegionWorkModel([0,0,1,0,10,0,0,0])
    ctx.comm=SimpleNamespace(bcast=lambda value,root=0:value)
    ctx.t=SimpleNamespace(lane=SimpleNamespace(getLength=lambda e:100,getMaxSpeed=lambda e:10),
                          simulation=SimpleNamespace(getOption=lambda name:str(network)))
    lengths,bins,links,props=ctx._forecast()
    assert props['a']==(1,1,10)
    assert bins[0]['a']==pytest.approx(130)
    assert bins[0]['b']==pytest.approx(130)
