"""Untimed real-trajectory sampling, then isolated fixed-shape Graph microbenchmarks."""
import json
from pathlib import Path
import statistics as S
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools')]


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=str)+'\n')


def times(torch, fn):
    for _ in range(5): fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(100): fn()
    return graph


def compare_times(torch, a, b):
    graphs = {'A': times(torch, a), 'B': times(torch, b)}
    samples = {'A': [], 'B': []}
    for _ in range(10):
        for side in ('A', 'B', 'B', 'A'):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record(); graphs[side].replay(); end.record(); end.synchronize()
            samples[side].append(start.elapsed_time(end)*10)
    return samples


def main(out, variant):
    import public_test as contest
    contest.configure_runtime()
    import torch
    from mlp_dispatch_token_worker import seed
    from mlp_native_environment import environment, require_runtime
    from long_kv_attention.solution import Solution as Current
    from persistent_decode.kernel import project
    from long_kv_attention.kernel import attention
    seed(torch)
    env = environment(torch); require_runtime(torch, env)
    if not str(env['arch']).startswith('gfx936'): raise ValueError('Expected gfx936')
    layers, positions = (0, 13, 26), (32, 159, 286)

    class Capture(Current):
        decode_mode = 'eager'

        def _joined_projection(self, layer, x):
            self.sample_layer = layer
            position = int(self._position.item())
            if layer in layers and position in positions:
                if variant == 'joined': self.samples.append((layer, position, x.clone()))
            return super()._joined_projection(layer, x)

        def _allocate(self, batch, capacity):
            super()._allocate(batch, capacity)
            original = self._attention_fn
            if variant == 'attention':
                def observe(q, k, v, visible, scale):
                    position = int(self._position.item())
                    if self.sample_layer in layers and position in positions:
                        self.samples.append((self.sample_layer, position, q.clone(), k.clone(), v.clone(), visible.clone(), scale))
                    return original(q, k, v, visible, scale)
                self._attention_fn = observe

    solution = Capture(ROOT/'progen2/checkpoints/progen2-medium', ROOT/'progen2/tokenizer.json')
    from mlp_native_common import sha
    from mlp_native.runtime import load_native
    native = load_native()
    local_identity = dict(tokenizer_sha256=sha(solution.tokenizer_path),
                          assets={str(p.relative_to(solution.model_dir)):sha(p) for p in sorted(solution.model_dir.glob('*'))
                                  if p.is_file() and p.suffix in ('.json','.bin','.safetensors')},
                          native=dict(path=native.library(), sha256=sha(native.library())))
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    result = dict(variant=variant, environment=env, runtime=local_identity, decision='RUNNING', rows=[],
                  samples='layers 0/13/26; positions 32/159/286; actual control trajectory',
                  end_to_end='NOT_RUN', physical_hbm_bytes=None, occupancy=None)
    with torch.inference_mode():
        for case in ([cases[0], cases[2], cases[1]] if variant == 'joined' else [cases[1]]):
            solution.samples = []
            value = solution.generate(case['prefixes'], case['new_tokens'])
            if value != case['reference_outputs']: raise ValueError('NUMERICAL_FAILURE: eager control Tokens')
            if len(solution.samples) != 9: raise ValueError('Missing actual trajectory samples')
            for sample in solution.samples:
                layer, position, *data = sample
                if variant == 'joined':
                    x, = data
                    def a(): return Current._joined_projection(solution, layer, x)
                    def b(): return project(x, solution._joined_weights[layer], solution._joined_biases[layer], persistent=False, workers=168)[0]
                    reference, candidate = a(), b()
                    exact = all(torch.equal(x, y) for x, y in zip(reference, candidate))
                    finite = all(bool(torch.isfinite(x).all()) for x in candidate)
                    error = max((x-y).abs().max().item() for x, y in zip(reference, candidate))
                    acceptable = exact and finite
                    _, compiled = project(x, solution._joined_weights[layer], solution._joined_biases[layer], persistent=False, workers=168)
                else:
                    q, k, v, visible, scale = data
                    pos = torch.tensor(position, dtype=solution._position.dtype, device=solution.device)
                    from attention_cap288.kernel import attention as control_attention
                    def a(): return control_attention(q, k, v, visible, scale=scale)
                    def b(): return attention(q, k, v, pos, scale=scale, tile=128)[0]
                    reference, candidate = a(), b()
                    exact = torch.equal(reference, candidate)
                    finite = bool(torch.isfinite(candidate).all())
                    error = (reference-candidate).abs().max().item()
                    acceptable = finite and torch.allclose(reference, candidate, atol=1e-4, rtol=1e-4)
                    _, compiled = attention(q, k, v, pos, scale=scale, tile=128)
                samples = compare_times(torch, a, b)
                reduction = 100*(1-S.median(samples['B'])/S.median(samples['A']))
                row = dict(batch=case['batch_size'], layer=layer, position=position, effective_length=position+1,
                           exact=exact, finite=finite, max_abs_error=error, acceptable=bool(acceptable),
                           samples_us=samples, reduction_pct=reduction,
                           registers=getattr(compiled, 'n_regs', None), spills=getattr(compiled, 'n_spills', None))
                result['rows'].append(row); write(out/'local.json', result)
                if not acceptable: raise ValueError('NUMERICAL_FAILURE: local operator gate')
            solution.samples.clear()
    rows = result['rows']
    # Freeze per-batch aggregate and per-sample regression checks before hardware execution.
    threshold = 1 if variant == 'joined' else 3
    groups = {b: [r for r in rows if r['batch'] == b] for b in sorted({r['batch'] for r in rows})}
    reductions = {b: 100*(1-sum(S.median(r['samples_us']['B']) for r in rs)/sum(S.median(r['samples_us']['A']) for r in rs)) for b, rs in groups.items()}
    passed = all(v >= threshold for v in reductions.values()) and all(r['reduction_pct'] > -1 for r in rows)
    result.update(decision='LOCAL_PASS' if passed else 'NO_GAIN', batch_reduction_pct=reductions)
    write(out/'local.json', result)
    return passed


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--variant', choices=('joined', 'attention'), required=True)
    args = parser.parse_args()
    main(args.out, args.variant)
