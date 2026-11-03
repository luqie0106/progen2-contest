"""Real-model FP32 Q/K/V capture and HIP Graph local screen (not a model benchmark)."""
import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from cross_module_gemm.solution import Solution
from fused_decode_attention.kernel import attention


class Captured(Exception):
    pass


def collect(model, case, count):
    snapshots = []
    original = F.scaled_dot_product_attention
    calls = 0
    cap = case['prefix_tokens'] + count
    def hook(q, k, v, *args, **kwargs):
        nonlocal calls
        if q.shape[-2] == 1 and k.shape[-2] == cap:
            step, layer = divmod(calls, 27)
            calls += 1
            if layer == 0 and step in (0, count - 2):
                snapshots.append((step, q.clone(), k.clone(), v.clone(),
                                  kwargs['attn_mask'].reshape(-1).clone(), kwargs['scale']))
                if step == count - 2:
                    raise Captured()
        return original(q, k, v, *args, **kwargs)
    model.decode_mode = 'eager'
    F.scaled_dot_product_attention = hook
    try:
        model.generate(case['prefixes'], count)
    except Captured:
        pass
    finally:
        F.scaled_dot_product_attention = original
        model.reset()
    if len(snapshots) != 2:
        raise RuntimeError(f'Expected two decode snapshots, got {len(snapshots)}')
    return snapshots


def screen(snapshot):
    step, q, k, v, mask, scale = snapshot
    def reference():
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask.view(1,1,1,-1),
                                              dropout_p=0.0, is_causal=False, scale=scale)
    out = torch.empty_like(q)
    def fused():
        return attention(q, k, v, mask, out, scale)
    with sdpa_kernel(SDPBackend.MATH):
        for _ in range(5):
            reference(); fused()
        torch.cuda.synchronize()
        a = reference(); b = fused()
        diff = (a-b).abs()
        close = torch.allclose(a, b, atol=1e-5, rtol=1e-4)
        row = dict(step=step, batch=q.shape[0], capacity=k.shape[2], visible=int(mask.sum()),
                   q_stride=q.stride(), k_stride=k.stride(), v_stride=v.stride(),
                   max_abs=float(diff.max()), max_rel=float((diff / a.abs().clamp_min(1e-30)).max()),
                   allclose=bool(close), finite=bool(torch.isfinite(a).all() and torch.isfinite(b).all()))
        if not row['allclose'] or not row['finite']:
            raise RuntimeError('NUMERICAL_FAILURE ' + json.dumps(row))
        # Exercise boundaries and exceptional inputs against the same math backend.
        edge_results = {}
        for name in ('empty_mask', 'one_visible', 'nan_q', 'inf_q', 'masked_nan_k'):
            eq, ek, ev, em = q.clone(), k.clone(), v.clone(), mask.clone()
            if name == 'empty_mask': em.zero_()
            if name == 'one_visible':
                em.zero_(); em[0] = True
            if name == 'nan_q': eq[0, 0, 0, 0] = float('nan')
            if name == 'inf_q': eq[0, 0, 0, 0] = float('inf')
            if name == 'masked_nan_k':
                em[-1] = False; ek[0, 0, -1, 0] = float('nan')
            expected = F.scaled_dot_product_attention(eq, ek, ev, attn_mask=em.view(1,1,1,-1),
                                                     dropout_p=0.0, is_causal=False, scale=scale)
            actual = attention(eq, ek, ev, em, scale=scale)
            edge_results[name] = bool(torch.allclose(expected, actual, atol=1e-5, rtol=1e-4, equal_nan=True))
        row['edge_cases'] = edge_results
        if not all(edge_results.values()):
            raise RuntimeError('NUMERICAL_FAILURE ' + json.dumps(row))
        ga, gb = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(ga):
            graph_a = reference()
        with torch.cuda.graph(gb):
            fused()
        # Replay after changing both inputs and visibility; do not recapture.
        previous = out.clone()
        q.add_(0.03125)
        mask[-1] = ~mask[-1]
        ga.replay(); gb.replay(); torch.cuda.synchronize()
        row['graph_changed_input_allclose'] = bool(torch.allclose(graph_a, out, atol=1e-5, rtol=1e-4))
        row['graph_output_changed'] = bool(not torch.equal(previous, out))
        if not row['graph_changed_input_allclose'] or not row['graph_output_changed']:
            raise RuntimeError('GRAPH_OR_NUMERICAL_FAILURE ' + json.dumps(row))
        for _ in range(10):
            ga.replay(); gb.replay()
        torch.cuda.synchronize()
        samples = {'A': [], 'B': []}
        for i in range(40):
            for name, graph in ((('A',ga),('B',gb)) if i % 2 == 0 else (('B',gb),('A',ga))):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                for _ in range(20): graph.replay()
                end.record(); end.synchronize()
                samples[name].append(start.elapsed_time(end)*1000/20)
        row['event_us_median'] = {name: statistics.median(values) for name, values in samples.items()}
        row['event_us_samples'] = samples
        row['fused_kernel_launches_per_call'] = 1
        row['fused_intermediate_global_tensors'] = 0
        row['sdpa_kernel_launches'] = 'not measured; use ROCm profiler'
        row['sdpa_intermediate_tensors'] = 'not measured; use ROCm profiler'
        return row


def main():
    if not torch.cuda.is_available() or not torch.version.hip:
        raise RuntimeError('Real HIP GPU required')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text(encoding='utf-8'))['loads']
    model = Solution(str(ROOT/'progen2/checkpoints/progen2-medium'), str(ROOT/'progen2/tokenizer.json'))
    rows = []
    with torch.inference_mode():
        for index, count in [(0,256), (2,256), (1,256), (2,512), (3,64)]:
            for snapshot in collect(model, cases[index], count):
                row = screen(snapshot)
                rows.append(row)
                print(json.dumps(row), flush=True)
                if row['event_us_median']['B'] >= row['event_us_median']['A']:
                    raise RuntimeError('NO_GAIN: local screen stopped')
    print(json.dumps({'status':'LOCAL_SCREEN_PASSED_REQUIRES_FULL_TOKEN_GATE', 'rows':len(rows)}))


if __name__ == '__main__':
    main()
