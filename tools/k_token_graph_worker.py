"""One gfx936 process: unchanged Benchmark followed by untimed diagnostics."""
import argparse
import json
from pathlib import Path
import runpy
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mlp_native_common import write
from cross_module_gemm_worker import runtime, record_model


def progress(solution, count, length):
    d = solution.diagnostics()
    expected = dict(counter=count, position=length+count-1,
                    visible=length+count-1, all_kv_fp32=True)
    if any(d[key] != value for key, value in expected.items()):
        raise ValueError('Device state progression failure: '+str(d))
    steps = count-1
    if hasattr(solution, 'k'):
        width = min(solution.k, length+count)
        chunks, tail = divmod(steps, width)
        sizes = [width]*chunks + [1]*tail
        if d['replay_sizes'] != sizes:
            raise ValueError('Replay sizes differ')
        calls = len(sizes)
    else:
        calls = steps
    if d['replay_calls'] != calls:
        raise ValueError('Replay count differs')
    return d


class ReplayTimer:
    def __init__(self, graph, steps, records, torch):
        self.graph, self.steps, self.records, self.torch = graph, steps, records, torch

    def replay(self):
        start = self.torch.cuda.Event(enable_timing=True)
        end = self.torch.cuda.Event(enable_timing=True)
        start.record()
        t = time.perf_counter()
        self.graph.replay()
        host = time.perf_counter()-t
        end.record()
        self.records.append((self.steps, host, start, end))


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    torch, contest, env = runtime(args.out)
    case = next(c for c in json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
                if c['batch_size'] == 1)
    original_load, original_validate = contest.load_solution, contest.validate_outputs
    holder, outputs = {}, []

    def load(*a, **kw):
        solution = original_load(*a, **kw)
        if args.k:
            solution.k = args.k
        holder['solution'] = solution
        record_model(args.out, solution)
        return solution

    def validate(value, batch, count):
        result = original_validate(value, batch, count)
        solution = holder.get('solution')
        if solution is not None and solution._request is not None:
            outputs.append(dict(outputs=value, diagnostics=progress(solution, count, case['prefix_tokens'])))
            write(args.out/'outputs.json', outputs)
        return result

    contest.load_solution, contest.validate_outputs = load, validate
    entry = 'k_token_graph' if args.k else 'long_kv_attention'
    sys.argv = ['benchmark_inference.py', '--submission', str(ROOT/entry),
                '--warmup', '1', '--repeat', '3', '--load', case['id'],
                '--output-root', str(args.out/'benchmark')]
    try:
        runpy.run_path(str(ROOT/'tools/benchmark_inference.py'), run_name='__main__')
    finally:
        contest.load_solution, contest.validate_outputs = original_load, original_validate
    solution = holder['solution']
    benchmark = list((args.out/'benchmark').glob('*/result.json'))
    data = json.loads(benchmark[0].read_text())
    if data['status'] != 'completed' or not all(r['exact_match'] for r in data['loads'][0]['runs']):
        raise ValueError('Full Token mismatch; no promotion')
    # Instrument ONLY a separate diagnostic generation. Event creation and
    # observers never enter the unchanged full-generation Benchmark samples.
    records = []
    original_graph = solution._graph
    replay_decode = solution._replay_decode
    host_schedule = {}
    def scheduled(steps):
        start = time.perf_counter()
        replay_decode(steps)
        host_schedule['loop_wall_s'] = time.perf_counter()-start
    solution._replay_decode = scheduled
    solution._graph = ReplayTimer(original_graph, 1, records, torch)
    if args.k:
        original_chunk = solution._chunk_graph
        solution._chunk_graph = ReplayTimer(original_chunk, solution._chunk_size, records, torch)
    try:
        solution.reset()
        torch.cuda.synchronize()
        t = time.perf_counter()
        actual = solution.generate(case['prefixes'], case['new_tokens'])
        torch.cuda.synchronize()
        instrumented_s = time.perf_counter()-t
        if actual != case['reference_outputs']:
            raise ValueError('Diagnostic Token mismatch')
        diag = progress(solution, case['new_tokens'], case['prefix_tokens'])
        timings = [dict(steps=n, host_enqueue_s=h, device_event_ms=a.elapsed_time(b))
                   for n, h, a, b in records]
        write(args.out/'replay-timings.json', dict(
            scope='separate instrumented generation; event spans, not kernel busy-time',
            full_generation_s=instrumented_s, diagnostics=diag, replays=timings,
            host_enqueue_total_s=sum(r['host_enqueue_s'] for r in timings),
            host_schedule_loop_wall_s=host_schedule['loop_wall_s'],
            device_replay_event_total_ms=sum(r['device_event_ms'] for r in timings),
            device_decode_span_ms=records[0][2].elapsed_time(records[-1][3])))
    finally:
        solution._graph = original_graph
        solution._replay_decode = replay_decode
        if args.k:
            solution._chunk_graph = original_chunk
    # Tail, short-request, reset and context-overflow checks; original
    # reference suffixes remain validation-only and are never fed into decode.
    boundary = []
    for count in (1, 2, 3, 8, 9, 10, 9):
        actual = solution.generate(case['prefixes'], count)
        row = dict(count=count, outputs=actual, diagnostics=progress(solution, count, case['prefix_tokens']))
        boundary.append(row)
        write(args.out/'boundary.json', boundary)
        if actual != [r[:count] for r in case['reference_outputs']]:
            raise ValueError('Short/tail/lifecycle Token mismatch')
    try:
        solution.generate(case['prefixes'], solution.max_len-case['prefix_tokens']+1)
    except ValueError as exc:
        if str(exc) != 'Request exceeds model context':
            raise
    else:
        raise ValueError('Context overflow accepted')
    write(args.out/'status.json', dict(passed=True, k=args.k, boundary='short/tail/reset and context overflow'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--k', type=int, choices=(0, 2, 4, 8), required=True)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args())
