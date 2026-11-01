#!/usr/bin/env python3
"""Position-only DCU microbench, intended AFTER the full-generation correctness gate."""
import argparse
import csv
import json
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--numerical-session', type=Path, required=True)
    p.add_argument('--repeat', type=int, default=50)
    args = p.parse_args()
    from run_position_state import verify_numerical_gate, source_identity
    gate = json.loads((args.numerical_session/'numerical_gate.json').read_text())
    assert gate['source_identity'] == source_identity(), 'Numerical gate source changed'
    verify_numerical_gate(args.numerical_session)
    assert args.repeat > 0
    args.out.mkdir(parents=True, exist_ok=False)
    import public_test as contest
    contest.configure_runtime()
    import torch
    from position_state_cache.core import PositionStateCache
    from profile_inference import count_launch_apis
    if not torch.cuda.is_available() or not torch.version.hip:
        raise RuntimeError('Real HIP required; no CPU timings substituted')
    runtime = json.loads((args.numerical_session/'numerical-A/runtime.json').read_text())
    assert (runtime['torch'], runtime['hip'], runtime['device']) == (torch.__version__, torch.version.hip, torch.cuda.get_device_name())
    device = torch.device('cuda:0')
    rows = []
    for offset, length in ((0, 32), (32, 1), (0, 512), (512, 1)):
        for mode in ('arange', 'hit', 'growth'):
            capacity = 1024 if mode == 'hit' else 4
            def prepare():
                return PositionStateCache(1024, device, initial_capacity=capacity)
            def op(cache):
                if mode == 'arange':
                    return torch.arange(offset, offset+length, dtype=torch.long, device=device).unsqueeze(0).view(-1, length)
                return cache.get(offset, length, device)
            cache = prepare()
            assert torch.equal(op(cache), torch.arange(offset, offset+length, device=device).view(1, length))
            wall, cpu, device_span = [], [], []
            for _ in range(args.repeat):
                cache = prepare()  # constructor allocation excluded, growth allocation INCLUDED
                torch.cuda.synchronize()
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                cpu0, t0 = time.process_time_ns(), time.perf_counter_ns()
                value = op(cache)
                enqueue_ns = time.perf_counter_ns()-t0
                cpu.append((time.process_time_ns()-cpu0)/1000)
                end.record()
                end.synchronize()  # measurement only; not part of runtime cache.get
                wall.append(dict(enqueue_us=enqueue_ns/1000, completed_us=(time.perf_counter_ns()-t0)/1000))
                device_span.append(start.elapsed_time(end)*1000)
                del value
            cache = prepare()
            torch.cuda.synchronize()
            allocated_before = torch.cuda.memory_allocated()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                                        profile_memory=True, record_shapes=True) as prof:
                value = op(cache)
                torch.cuda.synchronize()  # explicit diagnostic boundary, same for all modes
            allocated_after = torch.cuda.memory_allocated()
            averages = list(prof.key_averages())
            prefix = f'{mode}-p{offset}-l{length}'
            with (args.out/(prefix+'.csv')).open('w') as f:
                writer = csv.writer(f)
                writer.writerow(['name','calls','cpu_self_us','device_self_us','cpu_memory_bytes','device_memory_bytes'])
                for event in averages:
                    writer.writerow([event.key,event.count,event.self_cpu_time_total,
                                     getattr(event,'self_device_time_total',getattr(event,'self_cuda_time_total',None)),
                                     event.cpu_memory_usage,getattr(event,'device_memory_usage',getattr(event,'cuda_memory_usage',None))])
            rows.append(dict(mode=mode, offset=offset, length=length, repeat=args.repeat,
                             wall_samples=wall, cpu_process_us=cpu, cuda_event_span_us=device_span,
                             median_enqueue_us=statistics.median(x['enqueue_us'] for x in wall),
                             median_completed_us=statistics.median(x['completed_us'] for x in wall),
                             median_cpu_process_us=statistics.median(cpu), median_device_event_span_us=statistics.median(device_span),
                             live_allocation_delta_bytes=allocated_after-allocated_before,
                             retained_table_bytes=cache.table.numel()*cache.table.element_size(),
                             **count_launch_apis(averages)))
            del value
    (args.out/'result.json').write_text(json.dumps(dict(scope='microbench only; not end-to-end gain',
            torch=torch.__version__,hip=torch.version.hip,device=torch.cuda.get_device_name(),
            cuda_event_note='Event span includes host submission gaps, not cumulative kernel duration',
            cpu_note='process_time includes Python/measurement code; profiler CSV is separate instrumentation',
            allocation_note='live allocator delta is not allocation count or total allocated bytes; see profiler CSV',
            rows=rows),indent=2)+'\n')


if __name__ == '__main__':
    main()
