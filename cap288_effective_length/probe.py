"""One fixed Tile128 candidate, real middle-layer decode inputs and live lengths."""
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools'), str(ROOT/'progen2')]
from mlp_native_common import write

BATCHES = (1, 4, 8)
LENGTHS = (33, 160, 287)


def decide(rows):
    if [(r['batch'], r['length']) for r in rows] != [(b, n) for b in BATCHES for n in LENGTHS]:
        return dict(status='INCONCLUSIVE', eligible_batches=[])
    if any(not r['numerical']['passed'] or not r['stable'] or not r['same_kv_addresses'] for r in rows):
        return dict(status='INCONCLUSIVE', eligible_batches=[])
    batches = [b for b in BATCHES if sum(r['median_us']['B'] for r in rows if r['batch'] == b)
               < sum(r['median_us']['A'] for r in rows if r['batch'] == b)]
    return dict(status='LOCAL_PASS' if set(batches) & {1, 8} else 'NO_GAIN', eligible_batches=batches)


def main(out):
    import public_test as contest
    from cap288_effective_length.runtime import install_run_cache
    install_run_cache()
    contest.configure_runtime()
    import torch
    import triton
    from long_kv_attention.solution import Solution as Current
    from attention_cap288.kernel import attention as current_attention
    from long_kv_attention.kernel import attention as effective_attention
    from mlp_native_environment import environment, require_runtime
    from mlp_native_common import compare, sha
    from mlp_native.runtime import load_native
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    before = environment(torch)
    require_runtime(torch, before)
    if not str(before['arch']).startswith('gfx936'):
        raise RuntimeError('This probe requires real gfx936')
    write(out/'environment-before.json', before)

    class Capture(Current):
        decode_mode = 'eager'

        def _allocate(self, batch, capacity):
            super()._allocate(batch, capacity)
            original = self._attention_fn
            self.sample_calls = 0
            self.samples = {}

            def observe(q, k, v, visible, scale):
                step, layer = divmod(self.sample_calls, 27)
                self.sample_calls += 1
                length = 33+step
                if layer == 13 and length in LENGTHS:
                    self.samples[length] = dict(q=q.clone(), k=k.clone(), v=v.clone(),
                                                visible=visible.clone(), scale=scale)
                return original(q, k, v, visible, scale)
            self._attention_fn = observe

    model = Capture(ROOT/'progen2/checkpoints/progen2-medium', ROOT/'progen2/tokenizer.json')
    native = load_native()
    write(out/'runtime.json', dict(native_sha256=sha(native.__file__), native_path=native.__file__,
          triton=triton.__version__, metadata=model.metadata,
          assets={str(p.relative_to(model.model_dir)): sha(p) for p in sorted(model.model_dir.glob('*'))
                  if p.is_file() and p.suffix in ('.json', '.bin', '.safetensors')},
          tokenizer_sha256=sha(model.tokenizer_path)))
    cases = json.loads((out/'cases.json').read_text())['loads']
    result = dict(status='RUNNING', rows=[], tile=128, layer=13, replay_calls=100,
                  samples_per_arm=20, capture_per_arm_per_batch=1,
                  full_candidate_tokens='NOT_RUN', candidate_argmax='DEFERRED_FULL_TOKEN_GATE', profiler=False)
    write(out/'local.json', result)
    with torch.inference_mode():
        for batch in BATCHES:
            case = next(c for c in cases if c['batch_size'] == batch and c['prefix_tokens'] == 32)
            outputs = model.generate(case['prefixes'], 256)
            if outputs != [v[:256] for v in case['reference_outputs']]:
                raise RuntimeError('Control real-input collection Token mismatch')
            if sorted(model.samples) != list(LENGTHS) or model._key != (batch, 288):
                raise RuntimeError('Missing real middle-layer inputs at fixed capacity 288')
            sample = model.samples[33]
            q, k, v, visible = (sample[n].clone() for n in ('q', 'k', 'v', 'visible'))
            position = torch.tensor(32, device=model.device, dtype=torch.long)
            scale = sample['scale']
            addresses = [t.data_ptr() for t in (q, k, v, visible, position)]
            functions = dict(A=lambda: current_attention(q, k, v, visible, scale=scale),
                             B=lambda: effective_attention(q, k, v, position, scale=scale, tile=128)[0])
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(5):
                    for fn in functions.values():
                        fn()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            graphs, values = {}, {}
            for name, fn in functions.items():
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(100):
                        value = fn()
                graphs[name], values[name] = graph, value
            _, compiled = effective_attention(q, k, v, position, scale=scale, tile=128)
            binary = compiled.asm['hsaco']
            (out/f'b{batch}-tile128.hsaco').write_bytes(binary)
            write(out/f'b{batch}-compiler.json', dict(hsaco_sha256=hashlib.sha256(binary).hexdigest(),
                  registers=getattr(compiled, 'n_regs', None), spills=getattr(compiled, 'n_spills', None)))
            saved = {}
            for length in LENGTHS:
                sample = model.samples[length]
                for name, tensor in zip(('q', 'k', 'v', 'visible'), (q, k, v, visible)):
                    tensor.copy_(sample[name])
                position.fill_(length-1)
                # The SAME captured graphs and addresses now observe a new device length.
                for graph in graphs.values():
                    graph.replay()
                torch.cuda.synchronize()
                first = {name: tensor.clone() for name, tensor in values.items()}
                numerical = compare(torch, first['A'], first['B'])
                graphs['B'].replay()
                torch.cuda.synchronize()
                stable = torch.equal(first['B'], values['B'])
                samples = dict(A=[], B=[])
                for _ in range(10):
                    for name in ('A', 'B', 'B', 'A'):
                        begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        begin.record()
                        graphs[name].replay()
                        end.record()
                        end.synchronize()
                        samples[name].append(begin.elapsed_time(end)*10)  # us per attention, 100 calls
                medians = {name: statistics.median(xs) for name, xs in samples.items()}
                saved[length] = dict(**{n: t.cpu() for n, t in zip(('q', 'k', 'v', 'visible'), (q, k, v, visible))},
                                     A=first['A'].cpu(), B=first['B'].cpu(), B_after_replays=values['B'].cpu())
                row = dict(batch=batch, length=length, samples_us=samples, median_us=medians,
                           reduction_pct=100*(1-medians['B']/medians['A']), numerical=numerical,
                           stable=stable, buffer_addresses=addresses, same_kv_addresses=addresses == [t.data_ptr() for t in (q,k,v,visible,position)],
                           q_shape=list(q.shape), kv_shape=list(k.shape), q_stride=list(q.stride()), kv_stride=list(k.stride()))
                result['rows'].append(row)
                write(out/'local.json', result)
                print('LOCAL', batch, length, medians, 'REDUCTION_PCT', row['reduction_pct'],
                      'NUMERICAL', numerical['passed'], 'STABLE', stable, flush=True)
            # Rewind length on the original capture to detect a baked-in loop bound.
            sample = model.samples[33]
            for name, tensor in zip(('q', 'k', 'v', 'visible'), (q, k, v, visible)):
                tensor.copy_(sample[name])
            position.fill_(32)
            graphs['B'].replay()
            torch.cuda.synchronize()
            saved[33]['B_rewind'] = values['B'].cpu()
            if not torch.equal(saved[33]['B_rewind'], saved[33]['B']):
                raise RuntimeError('Device length rewind changed the original output')
            torch.save(saved, out/f'b{batch}-samples.pt')
            for graph in graphs.values():
                graph.reset()
            del graphs, values, saved
    result.update(decide(result['rows']))
    write(out/'local.json', result)
    write(out/'environment-after.json', environment(torch))
    print('LOCAL_DECISION', result['status'], 'ELIGIBLE_BATCHES', result['eligible_batches'], flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
