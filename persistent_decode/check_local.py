"""Dependency-free checks of tile ownership and interval accounting, not GPU tests."""
import json
from types import SimpleNamespace
from probe import trace_summary, graph_trace_summary, worker_decisions


for workers in (80, 84, 160, 168):
    tiles = [t for pid in range(workers) for t in range(pid, 168, workers)]
    assert len(tiles) == len(set(tiles)) == 168
    assert sorted(tiles) == list(range(168))
    qcols = [t*64+c for t in tiles if t < 72 for c in range(64)]
    mcols = [t*64+c-4608 for t in tiles if t >= 72 for c in range(64)]
    assert sorted(qcols) == list(range(4608))
    assert sorted(mcols) == list(range(6144))

events = [dict(cat='kernel', ph='X', ts=lo, dur=hi-lo, name='example')
          for lo, hi in ((10, 20), (15, 25), (30, 40))]
events.append(dict(cat='gpu_memcpy', ph='X', ts=0, dur=50, name='copy'))
r = trace_summary(SimpleNamespace(read_text=lambda: json.dumps(dict(traceEvents=events))))
assert (r['kernel_count'], r['busy_union_us'], r['kernel_span_us'], r['gap_us']) == (3,25,30,5)
assert trace_summary(SimpleNamespace(read_text=lambda: '{"traceEvents":[]}'))['status'] == 'unavailable'
events = [dict(name='hipGraphLaunch', ph='X', args={'correlation': 7, 'External id': 5}),
          dict(name='target', cat='kernel', ph='X', ts=10, dur=5, args={'correlation': 7, 'External id': 5}),
          dict(name='unrelated', cat='kernel', ph='X', ts=0, dur=2, args={'correlation': 8, 'External id': 6})]
r = graph_trace_summary(SimpleNamespace(read_text=lambda: json.dumps(dict(traceEvents=events))))
assert r['kernel_count'] == 1 and r['excluded_kernel_count'] == 1 and r['gap_us'] == 0
events.append(events[0])
assert graph_trace_summary(SimpleNamespace(read_text=lambda: json.dumps(dict(traceEvents=events))))['status'] == 'unavailable'
# Different winners by batch must not be promoted as a single candidate.
rows = [dict(numerical={n: {'exact': True} for n in ('F','P','P84','P160')},
             graph_trace={n: {'status': 'observed'} for n in ('A','F','P','P84','P160')},
             median_us=dict(A=100, F=95, P=130, P84=a, P160=b)) for a,b in ((90,110),(110,90))]
assert set(worker_decisions(rows).values()) == {'NO_GAIN'}
print('LOCAL_STATIC_CHECK_PASS; GPU compilation/execution NOT_RUN')
