"""Frozen Gate2 policy using the existing paired.stable_positive implementation."""
from mlp_native_common import paired
import math

TOKEN_ARCHIVE_SHA256='ebf5f398fa503baaac1278b45ff3e6a88a98b55e1838cd07412f0ee21462b6ed'
TOKEN_SESSION='results/mlp-dispatch-tokens/20261101-175606'
CONFIG=dict(layers=[0,13,26],scopes=['block','mlp_bound'],blocks=8,repeats=16,warmup=5,seed=20261101,
            variants={'A':'qk_joint_rope','B':'candidate C: mlp_block_dispatch'},
            decode='existing paired.stable_positive, required in both scopes',
            prefill_max_mean_regression=0.01,rtol=1e-4,atol=1e-5,
            token_archive_sha256=TOKEN_ARCHIVE_SHA256,benchmark=False,profiler=False)


def evaluate(phase,raw):
    if phase not in ('prefill','decode'):raise ValueError('Unknown phase')
    if len(raw)!=32 or [r['block'] for r in raw]!=[i for i in range(8) for _ in range(4)]:
        raise ValueError('Expected exactly 8 complete ABBA blocks')
    if any(not math.isfinite(r[k]) or r[k]<=0 for r in raw for k in ('wall_us','host_enqueue_us')):
        raise ValueError('Invalid timing')
    statistics=paired(raw)
    passed=(statistics['stable_positive'] if phase=='decode' else
            statistics['B']['mean']<=statistics['A']['mean']*1.01)
    return dict(passed=bool(passed),comparison=statistics)
