"""Phase-1 only: full replay trace and matched-shape SDPA graph cost estimate.

This does not implement bucketing or change the official benchmark. Component
ratios are estimates, not kernel attribution or end-to-end performance results.
"""
import argparse
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model-dir', required=True)
    p.add_argument('--tokenizer', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--load', default='load3_b4_l32_g512')
    a = p.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    import public_test
    public_test.configure_runtime()
    import torch
    from torch.nn import functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel
    if not torch.cuda.is_available() or torch.version.hip is None:
        raise RuntimeError('Real HIP device required; no CPU/eager fallback')
    from full_step_graph.solution import Solution
    case = next(c for c in json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads'] if c['id'] == a.load)
    b, prefix, generated = (case[k] for k in ('batch_size', 'prefix_tokens', 'new_tokens'))
    s = Solution(a.model_dir, a.tokenizer)
    torch.cuda.synchronize()
    t = time.perf_counter()
    s.generate(case['warmup_prefixes'], generated)
    torch.cuda.synchronize()
    preparation_s = time.perf_counter()-t
    s.reset()
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    captures = s._capture_count
    t = time.perf_counter()
    result = s.generate(case['prefixes'], generated)
    torch.cuda.synchronize()
    generation_s = time.perf_counter()-t
    if result != case['reference_outputs']:
        raise RuntimeError('STOP: full token mismatch against frozen public reference')
    if s._capture_count != captures or s._last_replays != generated-1:
        raise RuntimeError('Unexpected capture or missing replay')
    peak = torch.cuda.max_memory_allocated()
    # Reconstruct valid state before each standalone replay. Reset/warmup and
    # position setup are outside device events; never replay past capacity.
    def prepare():
        s._clear()
        s._position.fill_(prefix)
        s._visible[:prefix].fill_(True)
        s._counter.fill_(1)
    def event_sample(call, n):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        for _ in range(n):
            call()
        end.record(); end.synchronize()
        return start.elapsed_time(end)/n
    full = []
    with torch.inference_mode():
        for _ in range(9):
            prepare()
            full.append(event_sample(s._graph.replay, generated-1))
        prepare()
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                               torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(min(8, generated-1)):
                s._graph.replay()
            torch.cuda.synchronize()
        prof.export_chrome_trace(str(out/'full-replay-trace.json'))
        # Cache tensors reuse EXACT full-cache strides. Prefix views retain
        # long-cache batch/head strides; no contiguous conversion is introduced.
        rows = []
        capacity = prefix+generated
        lengths = sorted({prefix+1, (2*prefix+generated)//2, prefix+generated-1, capacity})
        q = torch.randn((b, s.heads, 1, s.head_width), device=s.device)
        for length in lengths:
            k = s._keys[0][:,:,:length]
            v = s._values[0][:,:,:length]
            mask = torch.ones((1,1,1,length), dtype=torch.bool, device=s.device)
            def attention():
                return F.scaled_dot_product_attention(q,k,v,attn_mask=mask,
                    dropout_p=0.0,is_causal=False,scale=s.scales[0])
            with sdpa_kernel(SDPBackend.MATH):
                for _ in range(3): attention()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    # Serial chain of 27 independent calls models aggregate
                    # Attention cost only; it does NOT generate any tokens.
                    outputs = [attention() for _ in s.blocks]
            values = [event_sample(graph.replay, 50) for _ in range(9)]
            rows.append(dict(length=length,kv_stride=list(k.stride()),samples_ms=values,
                             median_ms=statistics.median(values)))
            del outputs, graph
    report = dict(status='PHASE1_COMPONENT_ESTIMATE_ONLY',load=a.load,
        torch=torch.__version__,hip=torch.version.hip,device=torch.cuda.get_device_name(),
        source_sha256=hashlib.sha256((ROOT/'full_step_graph/solution.py').read_bytes()).hexdigest(),
        capacity=capacity,effective_range=[prefix+1,prefix+generated-1],
        decode_replays=generated-1,capture_count=captures,capture_delta=0,
        warmup_including_capture_s=preparation_s,capture_time_s=None,
        peak_allocated_bytes=peak,generation_s=generation_s,token_consistency=1.0,
        full_replay_samples_ms=full,sdpa_27_layer_estimates=rows,
        estimated_attention_fraction=rows[-1]['median_ms']/statistics.median(full),
        warning='Synthetic component ratio is not actual graph attribution; inspect trace. '
                'One process is not a stable performance result. Capture-only time unmeasured.')
    (out/'audit.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
