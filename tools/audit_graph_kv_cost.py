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
    p.add_argument('--order', choices=('forward','reverse'), default='forward')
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
    from mlp_native_environment import environment, require_runtime
    env = environment(torch)
    require_runtime(torch, env)
    if (torch.cuda.get_device_name()!='BW' or not str(env['arch']).startswith('gfx936')
            or torch.__version__.split('+')[0]!='2.4.1' or torch.version.hip!='6.1.25065'):
        raise RuntimeError('Require real BW gfx936 / Torch 2.4.1 / HIP 6.1.25065')
    torch.manual_seed(1729)
    torch.cuda.manual_seed_all(1729)
    case = next(c for c in json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads'] if c['id'] == a.load)
    b, prefix, generated = (case[k] for k in ('batch_size', 'prefix_tokens', 'new_tokens'))
    s = Solution(a.model_dir, a.tokenizer)
    capture_times = []
    original_capture = s._capture
    def capture():
        torch.cuda.synchronize()
        started = time.perf_counter()
        original_capture()
        torch.cuda.synchronize()
        capture_times.append(time.perf_counter()-started)
    s._capture = capture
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
    (out/'outputs.json').write_text(json.dumps(dict(load=a.load,outputs=result,
        reference_outputs=case['reference_outputs']),indent=2)+'\n')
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
        graphs = {}
        graph_outputs = {}
        graph_resources = {}
        component_capture = {}
        capacity = prefix+generated
        lengths = sorted({prefix+1, (2*prefix+generated)//2, prefix+generated-1, capacity})
        q = torch.randn((b, s.heads, 1, s.head_width), device=s.device)
        if a.order == 'reverse': lengths.reverse()
        for length in lengths:
            keys = [k[:,:,:length] for k in s._keys]
            values = [v[:,:,:length] for v in s._values]
            mask = torch.ones((1,1,1,length), dtype=torch.bool, device=s.device)
            def attention():
                return [F.scaled_dot_product_attention(q,k,v,attn_mask=mask,
                    dropout_p=0.0,is_causal=False,scale=scale)
                    for k,v,scale in zip(keys,values,s.scales)]
            with sdpa_kernel(SDPBackend.MATH):
                for _ in range(3): attention()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                started = time.perf_counter()
                with torch.cuda.graph(graph):
                    outputs = attention()
                torch.cuda.synchronize()
                component_capture[length] = time.perf_counter()-started
            graphs[length] = graph
            graph_outputs[length] = outputs
            graph_resources[length] = (keys, values, mask)
            # Eager component scopes expose actual ATen/device links and GEMM
            # dispatch for this shape. They cannot attribute the full graph.
            with sdpa_kernel(SDPBackend.MATH), torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU,
                                torch.profiler.ProfilerActivity.CUDA]) as component_prof:
                with torch.profiler.record_function('SDPA_27_LENGTH_%d'%length):
                    attention()
                torch.cuda.synchronize()
            component_prof.export_chrome_trace(str(out/('sdpa-%d-eager-trace.json'%length)))
        samples = {length:[] for length in lengths}
        schedule = []
        for round_index in range(9):
            # Alternate order each round, reverse the first round in the other
            # independent process. All capture/profiling precedes measurement.
            order = lengths if round_index%2 == 0 else list(reversed(lengths))
            schedule.append(list(order))
            prepare()
            full.append(event_sample(s._graph.replay, generated-1))
            for length in order:
                for _ in range(10): graphs[length].replay()
                samples[length].append(event_sample(graphs[length].replay, 50))
        for length in sorted(lengths):
            rows.append(dict(length=length,kv_stride=list(s._keys[0][:,:,:length].stride()),
                distinct_kv_layers=len(s._keys),samples_ms=samples[length],
                median_ms=statistics.median(samples[length]),capture_s=component_capture[length]))
    report = dict(status='PHASE1_COMPONENT_ESTIMATE_ONLY',load=a.load,
        torch=torch.__version__,hip=torch.version.hip,device=torch.cuda.get_device_name(),
        source_sha256=hashlib.sha256((ROOT/'full_step_graph/solution.py').read_bytes()).hexdigest(),
        capacity=capacity,effective_range=[prefix+1,prefix+generated-1],
        decode_replays=generated-1,capture_count=captures,capture_delta=0,
        schema_version=2,order=a.order,component_schedule=schedule,
        environment=env,component_kv_policy='27 distinct layer caches; shared synthetic q',
        warmup_including_capture_s=preparation_s,capture_time_s=capture_times,
        peak_allocated_bytes=peak,generation_s=generation_s,token_consistency=1.0,
        full_replay_samples_ms=full,sdpa_27_layer_estimates=rows,
        estimated_attention_fraction=rows[-1]['median_ms']/statistics.median(full),
        warning='Synthetic component ratio is not actual graph attribution; inspect trace. '
                'One process is not a stable performance result. Capture time includes preparation.')
    (out/'audit.json').write_text(json.dumps(report,indent=2)+'\n')


if __name__ == '__main__':
    main()
