from types import SimpleNamespace

import pytest

from parallel_sumo_open import regional_runtime as runtime


def test_sub_quantum_native_work_is_measured_even_when_thread_clock_is_flat(monkeypatch):
    clock=[100.0]
    calls=[]
    def native_step():
        calls.append('native')
        clock[0]+=.0015
    ctx=SimpleNamespace(t=SimpleNamespace(simulationStep=native_step),compute_seconds=0.0)
    monkeypatch.setattr(runtime,'perf_counter',lambda:clock[0])
    monkeypatch.setattr(runtime,'thread_time',lambda:0.0,raising=False)
    runtime.advance_engine(ctx)
    assert calls==['native']
    assert ctx.compute_seconds==pytest.approx(.0015)
    # Python/communication time between engine calls is not native step work.
    clock[0]+=10
    runtime.advance_engine(ctx)
    assert ctx.compute_seconds==pytest.approx(.003)


def test_failed_native_step_does_not_publish_partial_compute_cost(monkeypatch):
    def fail():
        raise RuntimeError('native failed')
    ctx=SimpleNamespace(t=SimpleNamespace(simulationStep=fail),compute_seconds=.25)
    monkeypatch.setattr(runtime,'perf_counter',lambda:1)
    with pytest.raises(RuntimeError,match='native failed'):
        runtime.advance_engine(ctx)
    assert ctx.compute_seconds==.25
