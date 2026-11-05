"""Diagnostic only: per-kernel device time of the current integration's single-step Graph.

Builds the submission Solution, runs the chosen public request once (warm, output checked), then
profiles one more complete request (output checked again). Per-step numbers divide by new_tokens and
include prefill. Kernels are bucketed by name pattern; times are cumulative device activity, not wall
time. Not a Benchmark or Token evidence.
"""
import collections
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
BUCKETS = (
    ('hip_tiled_bk', r'gemv_tiled_bk'),
    ('hip_tiled', r'gemv_tiled'),
    ('attention', r'attn|attention|flash|decode|_fwd|softmax|sdpa'),
    ('rope_kv', r'rope|rotary|scatter|index_put|copy_kernel|cat'),
    ('layernorm_residual', r'layer_norm|norm|triton_(poi|red|per)'),
    ('gemm_rocblas', r'Cijk|gemm|rocblas|hipblaslt'),
    ('elementwise', r'elementwise|vectorized|unrolled|fill|mul|add'),
    ('reduce_argmax', r'reduce|argmax|max'),
)


def bucket(name):
    low = name.lower()
    for label, pattern in BUCKETS:
        if re.search(pattern, low):
            return label
    return 'other'


def main(load_id, out):
    import public_test as contest
    contest.configure_runtime()
    import torch
    sys.path.insert(0, str(ROOT / 'submission'))
    from submission.solution import Solution
    torch.backends.cuda.matmul.allow_tf32 = False
    case = next(c for c in json.loads((ROOT / 'public_test_data/public_cases.json').read_text())['loads']
                if c['id'] == load_id)
    model = Solution(ROOT / 'progen2/checkpoints/progen2-medium', ROOT / 'progen2/tokenizer.json', 'cuda:0')
    model.reset()
    result = model.generate(case['prefixes'], case['new_tokens'])
    torch.cuda.synchronize()
    if result != case['reference_outputs']:
        raise ValueError('Full Token output differs before profiling')
    # A shorter request changes the route, so profile one complete repeated request and divide by steps.
    from torch.profiler import ProfilerActivity, profile
    model.reset()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        again = model.generate(case['prefixes'], case['new_tokens'])
        torch.cuda.synchronize()
    if again != case['reference_outputs']:
        raise ValueError('Profiled Token output differs')
    totals, counts, names = collections.Counter(), collections.Counter(), collections.Counter()
    name_us = collections.Counter()
    for event in prof.events():
        if getattr(event, 'device_type', None) is None or str(event.device_type) != 'DeviceType.CUDA':
            continue
        label = bucket(event.name)
        totals[label] += event.device_time if hasattr(event, 'device_time') else event.cuda_time
        counts[label] += 1
        names[event.name[:120]] += 1
        name_us[event.name[:120]] += event.device_time if hasattr(event, 'device_time') else event.cuda_time
    total = sum(totals.values())
    steps = case['new_tokens']
    summary = dict(load=load_id, steps=steps, total_us_per_step=total / steps,
                   kernels_per_step=sum(counts.values()) / steps,
                   buckets={k: dict(us_per_step=v / steps, share=v / total, launches_per_step=counts[k] / steps)
                            for k, v in totals.most_common()},
                   top_names=names.most_common(40),
                   top_kernels_us_per_step=[(n, us / steps, names[n] / steps) for n, us in name_us.most_common(25)])
    model.reset()
    out.write_text(json.dumps(summary, indent=1))
    out.chmod(0o777)
    print(json.dumps({k: summary[k] for k in ('load', 'total_us_per_step', 'kernels_per_step')}))
    for k, v in summary['buckets'].items():
        print('%-20s %8.1f us %5.1f%% %6.1f launches' % (k, v['us_per_step'], 100 * v['share'], v['launches_per_step']))
    for n, us, launches in summary['top_kernels_us_per_step'][:12]:
        print('%8.1f us %6.2f launches  %s' % (us, launches, n[:90]))
    print('PROFILE_JSON', out)


if __name__ == '__main__':
    import torch
    with torch.inference_mode():
        main(sys.argv[1], Path(sys.argv[2]))
