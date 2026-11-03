"""One fixed B1/B8 local experiment. No retries, tuning search or promotion."""
import json
import hashlib
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'progen2')]


def write(path, value):
    path.write_text(json.dumps(value, indent=2, default=str)+'\n')


def trace_summary(path):
    events = json.loads(path.read_text())['traceEvents']
    kernels = [e for e in events if e.get('cat') == 'kernel' and e.get('ph') == 'X']
    intervals = sorted((e['ts'], e['ts']+e['dur']) for e in kernels)
    if not intervals:
        return dict(status='unavailable', kernel_count=None, gap_us=None)
    start, end = intervals[0]
    union = 0
    for lo, hi in intervals[1:]:
        if lo > end:
            union += end-start
            start, end = lo, hi
        else:
            end = max(end, hi)
    union += end-start
    span = max(b for a, b in intervals)-intervals[0][0]
    return dict(status='observed', kernel_count=len(kernels), busy_union_us=union,
                kernel_span_us=span, gap_us=span-union,
                kernels=[dict(name=e['name'], ts=e['ts'], dur=e['dur']) for e in kernels],
                interpretation='Observed interval gaps; not proof of removable scheduler cost',
                hbm_bytes=None, dependency_cost_us=None)


def graph_trace_summary(path):
    """Only kernels correlated to the unique replay; never infer from timing."""
    events = json.loads(path.read_text())['traceEvents']
    launches = [e for e in events if e.get('ph') == 'X' and e.get('name') == 'hipGraphLaunch']
    if len(launches) != 1:
        return dict(status='unavailable', reason='Expected one graph launch')
    args = launches[0].get('args', {})
    if args.get('correlation') is None or args.get('External id') is None:
        return dict(status='unavailable', reason='Missing graph correlation')
    kernels = [e for e in events if e.get('cat') == 'kernel' and e.get('ph') == 'X'
               and e.get('args', {}).get('correlation') == args['correlation']
               and e.get('args', {}).get('External id') == args['External id']]
    from types import SimpleNamespace
    summary = trace_summary(SimpleNamespace(read_text=lambda: json.dumps(dict(traceEvents=kernels))))
    summary['correlation'] = args['correlation']
    summary['excluded_kernel_count'] = sum(e.get('cat') == 'kernel' and e.get('ph') == 'X' for e in events)-len(kernels)
    return summary


def worker_decisions(rows):
    decisions = {}
    for name in ('P', 'P84', 'P160'):
        numeric = all(r['numerical'][name]['exact'] and r['numerical']['F']['exact'] for r in rows)
        observed = all(r['graph_trace'][n]['status'] == 'observed' for r in rows for n in ('A', 'F', name))
        faster = all(r['median_us'][name] < .99*min(r['median_us']['A'], r['median_us']['F']) for r in rows)
        decisions[name] = 'INCONCLUSIVE' if not numeric or not observed else 'LOCAL_PASS' if faster else 'NO_GAIN'
    return decisions


def main(out, workers_screen=False):
    import public_test as contest
    contest.configure_runtime()
    import torch
    import triton
    from long_kv_attention.solution import Solution as Current
    from persistent_decode.kernel import project
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    props = torch.cuda.get_device_properties(0)
    if not torch.version.hip or not props.gcnArchName.startswith('gfx936'):
        raise RuntimeError('This experiment requires HIP gfx936')

    class Capture(Current):
        decode_mode = 'eager'
        def _joined_projection(self, layer, x):
            if layer == 0 and not hasattr(self, 'sample'):
                self.sample = x.clone()
            return super()._joined_projection(layer, x)

    model = Capture(ROOT/'progen2/checkpoints/progen2-medium', ROOT/'progen2/tokenizer.json')
    result = dict(status='RUNNING', environment=dict(torch=torch.__version__,
                  hip=torch.version.hip, triton=triton.__version__, device=str(props)),
                  full_tokens='NOT_RUN', end_to_end='NOT_RUN', maximum_speedup=None,
                  eliminable_time_us=None, rows=[],
                  policy='B1 and B8: persistent median < both control and fusion by >=1%; exact local tensors; trace available')
    if workers_screen:
        result.update(experiment='workers-screen-v1', workers=dict(F=168, P=80, P84=84, P160=160),
                      policy='Each fixed worker count must beat A and F by >=1% on BOTH B1/B8; exact local tensors; graph-correlated trace required')
    write(out/'local.json', result)
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads'][:2]
    with torch.inference_mode():
        for case in cases:
            if hasattr(model, 'sample'):
                del model.sample
            outputs = model.generate(case['prefixes'], 2)
            if outputs != [v[:2] for v in case['reference_outputs']]:
                raise RuntimeError('Control short-token check failed')
            x = model.sample
            torch.save(dict(x=x.cpu(), weight=model._joined_weights[0].cpu(),
                            bias=model._joined_biases[0].cpu()), out/f"b{x.shape[0]}-input.pt")
            functions = dict(A=lambda: Current._joined_projection(model, 0, x),
                             F=lambda: project(x, model._joined_weights[0], model._joined_biases[0], persistent=False)[0],
                             P=lambda: project(x, model._joined_weights[0], model._joined_biases[0])[0])
            counts = dict(F=168, P=80)
            if workers_screen:
                counts.update(P84=84, P160=160)
                for name in ('P84', 'P160'):
                    functions[name] = lambda n=counts[name]: project(x, model._joined_weights[0], model._joined_biases[0], workers=n)[0]
            graphs, values, resources = {}, {}, {}
            for name, fn in functions.items():
                # Warm every specialization on a side stream before capture.
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        fn()
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    value = fn()
                graph.replay()
                torch.cuda.synchronize()
                graphs[name], values[name] = graph, tuple(t.clone() for t in value)
                if name != 'A':
                    _, compiled = project(x, model._joined_weights[0], model._joined_biases[0], workers=counts[name])
                    resources[name] = dict(registers=getattr(compiled, 'n_regs', None),
                                           spills=getattr(compiled, 'n_spills', None),
                                           shared=getattr(compiled.metadata, 'shared', None))
                    for suffix in ('amdgcn', 'hsaco'):
                        data = compiled.asm.get(suffix)
                        if data is not None:
                            path = out/f'b{x.shape[0]}-{name}.{suffix}'
                            path.write_bytes(data if isinstance(data, bytes) else data.encode())
            row = dict(batch=x.shape[0], resources=resources, samples_us={n: [] for n in functions},
                       host_submit_us={n: [] for n in functions}, numerical={}, trace={})
            for name in counts:
                row['numerical'][name] = dict(exact=all(torch.equal(a, b) for a, b in zip(values['A'], values[name])),
                    max_abs=max(float((a-b).abs().max()) for a, b in zip(values['A'], values[name])))
            torch.save({n: tuple(t.cpu() for t in ts) for n, ts in values.items()},
                       out/f'b{x.shape[0]}-outputs.pt')
            # Fixed mirrored order; each sample is one complete region Graph replay.
            order = list(functions)
            for _ in range(10):
                for name in order + order[::-1]:
                    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    begin.record()
                    start = time.perf_counter_ns()
                    graphs[name].replay()
                    row['host_submit_us'][name].append((time.perf_counter_ns()-start)/1000)
                    end.record()
                    end.synchronize()
                    row['samples_us'][name].append(begin.elapsed_time(end)*1000)
            for name, graph in graphs.items():
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                        torch.profiler.ProfilerActivity.CUDA]) as prof:
                    graph.replay()
                    torch.cuda.synchronize()
                path = out/f'b{x.shape[0]}-{name}.trace.json'
                prof.export_chrome_trace(str(path))
                row['trace'][name] = trace_summary(path)
            if workers_screen:
                row['graph_trace'] = {name: graph_trace_summary(out/f'b{x.shape[0]}-{name}.trace.json') for name in functions}
            med = {n: statistics.median(v) for n, v in row['samples_us'].items()}
            row['median_us'] = med
            row['local_pass'] = (all(v['exact'] for v in row['numerical'].values())
                and all(v['status'] == 'observed' for v in row['trace'].values())
                and med['P'] < 0.99*min(med['A'], med['F']))
            result['rows'].append(row)
            write(out/'local.json', result)
            print(json.dumps(row, default=str), flush=True)
    numeric = all(v['exact'] for r in result['rows'] for v in r['numerical'].values())
    observed = all(v['status'] == 'observed' for r in result['rows'] for v in r['trace'].values())
    result['status'] = ('LOCAL_PASS' if all(r['local_pass'] for r in result['rows']) else
                        'NO_GAIN' if numeric and observed else 'INCONCLUSIVE')
    if workers_screen:
        result['candidate_decisions'] = worker_decisions(result['rows'])
        statuses = list(result['candidate_decisions'].values())
        result['status'] = ('LOCAL_PASS' if 'LOCAL_PASS' in statuses else
                            'INCONCLUSIVE' if 'INCONCLUSIVE' in statuses else 'NO_GAIN')
    result['next'] = 'Full Token/Graph gate required before generation timing; no full megakernel promotion'
    write(out/'local.json', result)
    # One snapshot outside timing, after the libraries and JIT objects were loaded.
    paths = sorted({line.split()[-1] for line in Path('/proc/self/maps').read_text().splitlines()
                    if any(s in line for s in ('librocblas', 'libhipblas', 'libamdhip64',
                                              'libtorch_hip', 'mlp_native'))
                    and line.split()[-1].startswith('/')})
    paths += [str(p) for p in out.glob('*.hsaco')]
    write(out/'loaded-binaries.json', [dict(path=p, sha256=hashlib.sha256(Path(p).read_bytes()).hexdigest())
                                     for p in paths if Path(p).is_file()])


if __name__ == '__main__':
    main(Path(sys.argv[1]), workers_screen='--workers-screen' in sys.argv[2:])
