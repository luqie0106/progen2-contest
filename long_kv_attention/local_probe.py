"""Measure a bounded prototype on actual layer-0 inputs from a public decode."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools')]

import torch
import torch.nn.functional as F
import public_test
from long_kv_attention.kernel import attention
from mlp_native_environment import environment, require_runtime
from mlp_dispatch_token_worker import seed


class Sampled(Exception):
    pass


def graph_times(fn):
    for _ in range(5):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(100):
            fn()
    samples = []
    for _ in range(3):
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        graph.replay()
        b.record()
        b.synchronize()
        samples.append(a.elapsed_time(b)*10)  # microseconds per call
    return samples


def copy_ops(fn):
    # One untimed operator-level check; this is not a full inference profile.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as p:
        fn()
    return {e.key: e.count for e in p.key_averages() if 'copy' in e.key.lower() or 'clone' in e.key.lower()}


def main(path):
    public_test.configure_runtime()
    seed(torch)
    env = environment(torch)
    require_runtime(torch, env)
    if not str(env['arch']).startswith('gfx936'):
        raise ValueError('Expected gfx936')
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    case = cases[2]
    solution = public_test.load_solution(ROOT/'attention_cap288',
        ROOT/'progen2/checkpoints/progen2-medium', ROOT/'progen2/tokenizer.json', 'cuda:0')
    with torch.inference_mode():
        output = solution.generate(case['prefixes'], case['new_tokens'])
        if output != case['reference_outputs'] or solution._key != (4, 544):
            raise ValueError('Control full generation or shape failed')
        rows = []
        for position in (32, 288, 542):
            solution._position.fill_(position)
            solution._input.copy_(solution._tokens[:, position-32:position-31])
            solution._visible.zero_()
            solution._visible[:position+1] = True

            def sample(q, k, v, visible, scale):
                def baseline():
                    return F.scaled_dot_product_attention(q, k, v, attn_mask=visible.view(1,1,1,-1),
                        dropout_p=0.0, is_causal=False, scale=scale)
                with solution._math():
                    reference = baseline()
                    base_times = graph_times(baseline)
                    base_copies = copy_ops(baseline)
                trials = []
                for tile in (128, 256):
                    def candidate():
                        return attention(q, k, v, solution._position, scale=scale, tile=tile)
                    result, compiled = candidate()
                    torch.cuda.synchronize()
                    delta = (result-reference).abs()
                    times = graph_times(candidate)
                    info = getattr(compiled, 'metadata', None)
                    spills = getattr(compiled, 'n_spills', getattr(info, 'n_spills', None))
                    trial = {'tile': tile, 'max_abs_error': delta.max().item(),
                             'mean_abs_error': delta.mean().item(),
                             'finite': bool(torch.isfinite(result).all().item()),
                             'allclose_1e-4': bool(torch.allclose(result, reference, atol=1e-4, rtol=1e-4)),
                             'graph_us': times, 'copy_ops': copy_ops(candidate),
                             'registers': getattr(compiled, 'n_regs', None), 'spills': spills}
                    trials.append(trial)
                    # Test the second tile only when the first fails this local screen.
                    if trial['finite'] and trial['allclose_1e-4'] and all(x < y for x, y in zip(times, base_times)):
                        break
                rows.append({'position': position, 'effective_length': position+1,
                             'q_shape': list(q.shape), 'q_stride': list(q.stride()),
                             'kv_shape': list(k.shape), 'kv_stride': list(k.stride()),
                             'math_graph_us': base_times, 'math_copy_ops': base_copies, 'tiles': trials})
                Path(path).write_text(json.dumps({'environment': env, 'rows': rows}, indent=2, default=str)+'\n')
                raise Sampled()

            solution._attention_fn = sample
            try:
                with solution._math():
                    solution._fused_step()
            except Sampled:
                pass
        print('LOCAL_PROBE_COMPLETE', path, flush=True)


if __name__ == '__main__':
    main(sys.argv[1])
