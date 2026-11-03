"""Dependency-free checks of tile ownership and interval accounting, not GPU tests."""
import json
from types import SimpleNamespace
from probe import trace_summary


for workers in (80, 168):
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
print('LOCAL_STATIC_CHECK_PASS; GPU compilation/execution NOT_RUN')
