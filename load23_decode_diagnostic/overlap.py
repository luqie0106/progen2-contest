"""One-layer Graph overlap feasibility probe on saved real request states."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
from mlp_native_common import write

POSITIONS = {'load2_b8_l32_g256': (32, 160, 286),
             'load3_b4_l32_g512': (32, 287, 542)}
LAYER = 13


def clone_layout(tensor, torch):
    clone = torch.empty_strided(tensor.shape, tensor.stride(), dtype=tensor.dtype, device=tensor.device)
    clone.copy_(tensor)
    if clone.stride() != tensor.stride():
        raise ValueError('Sample stride changed')
    return clone


def sample(solution, case, torch):
    """Capture current operators' inputs/outputs during full eager generation."""
    samples = {}
    state = {'position': None, 'layer': None, 'projection': None}
    allocate, tail = solution._allocate, solution._compiled_tail
    selected = set(POSITIONS[case['id']])

    def allocate_observed(batch, capacity):
        allocate(batch, capacity)
        projection = solution._joined_projection
        state['projection'] = projection

        def joined(layer, x):
            if layer == 0:
                state['position'] = int(solution._position.item())
            state['layer'] = layer
            qkv, mlp_input = projection(layer, x)
            position = state['position']
            if layer == LAYER and position in selected:
                if position in samples:
                    raise ValueError('Duplicate trajectory sample')
                samples[position] = dict(qkv=clone_layout(qkv, torch),
                    mlp_input=clone_layout(mlp_input, torch),
                    keys=clone_layout(solution._keys[layer], torch),
                    values=clone_layout(solution._values[layer], torch),
                    visible=clone_layout(solution._visible, torch),
                    position=clone_layout(solution._position, torch))
            return qkv, mlp_input
        solution._joined_projection = joined

    def tail_observed(out, mlp_out, h, weight, bias, eps):
        result = tail(out, mlp_out, h, weight, bias, eps)
        position = state['position']
        if state['layer'] == LAYER and position in selected:
            item = samples[position]
            item.update(reference_out=clone_layout(out, torch),
                        reference_mlp=clone_layout(mlp_out, torch),
                        h=clone_layout(h, torch),
                        reference_h=clone_layout(result[0], torch),
                        reference_x=clone_layout(result[1], torch),
                        reference_k=solution._keys[LAYER][:, :, position].clone(),
                        reference_v=solution._values[LAYER][:, :, position].clone())
        return result

    solution._allocate = allocate_observed
    solution._compiled_tail = tail_observed
    solution.decode_mode = 'eager'
    try:
        outputs = solution.generate(case['prefixes'], case['new_tokens'])
    finally:
        solution._allocate = allocate
        solution._compiled_tail = tail
        if state['projection'] is not None:
            solution._joined_projection = state['projection']
        solution.decode_mode = 'graph'
    if set(samples) != selected or any('reference_x' not in v for v in samples.values()):
        raise ValueError('Incomplete sampled trajectory')
    return samples, outputs


def build_graphs(solution, item, torch):
    batch = item['qkv'].shape[0]
    block = solution.blocks[LAYER]
    ln = solution.blocks[LAYER + 1].ln_1
    solution._position.copy_(item['position'])

    def attention():
        q, v, k = item['qkv'].split(solution.width, dim=-1)
        shape = (batch, 1, solution.heads, solution.head_width)
        q = solution._rope_cache(q.view(shape), k.view(shape), v.view(shape),
                                solution.sin, solution.cos, item['position'],
                                item['keys'], item['values']).transpose(1, 2)
        out = solution._attention_fn(q, item['keys'], item['values'],
                                     item['visible'], solution.scales[LAYER])
        out = out.transpose(1, 2).contiguous().view(batch, 1, solution.width)
        return block.attn.resid_dropout(block.attn.out_proj(out))

    def mlp():
        return solution._joined_tail(LAYER, item['mlp_input'])

    def finish(out, mlp_out):
        return solution._compiled_tail(out, mlp_out, item['h'], ln.weight, ln.bias, ln.eps)

    # Warm all actual operators on the main stream before capture.
    for _ in range(3):
        out, m = attention(), mlp()
        finish(out, m)
    torch.cuda.synchronize()
    sequential = torch.cuda.CUDAGraph()
    with torch.cuda.graph(sequential):
        out_a, mlp_a = attention(), mlp()
        result_a = finish(out_a, mlp_a)

    main, branch = torch.cuda.Stream(), torch.cuda.Stream()
    parallel = torch.cuda.CUDAGraph()
    with torch.cuda.graph(parallel, stream=main):
        branch.wait_stream(main)
        out_b = attention()
        with torch.cuda.stream(branch):
            mlp_b = mlp()
        main.wait_stream(branch)
        result_b = finish(out_b, mlp_b)
    torch.cuda.synchronize()
    return {'A': (sequential, (out_a, mlp_a, *result_a)),
            'B': (parallel, (out_b, mlp_b, *result_b))}


def run(out, load):
    import public_test as contest
    from cap288_effective_length.runtime import install_run_cache
    os.environ['CAP288_EFFECTIVE_RUN'] = str(out.parent)
    install_run_cache()
    contest.configure_runtime()
    os.environ['TRITON_CACHE_DIR'] = str(out.parent / 'triton')
    os.environ['TORCHINDUCTOR_CACHE_DIR'] = str(out.parent / 'inductor')
    import torch
    from mlp_native_environment import environment, require_runtime
    from mlp_dispatch_token_worker import seed
    from mlp_native import runtime as native_runtime
    from load23_joined.solution import Solution as Joined
    from fc_out_splitk4.probe import metadata
    from linear_budget.runtime import identity
    from submission.solution import Solution

    out.mkdir(parents=True, exist_ok=False)
    seed(torch)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    env = environment(torch)
    require_runtime(torch, env)
    if not str(env['arch']).startswith('gfx936'):
        raise ValueError('Expected gfx936')
    pre = json.loads((ROOT / 'fc_out_full/prerequisite.json').read_text())
    path = Path(os.environ['PROGEN_MLP_NATIVE_SO']).resolve()
    if hashlib.sha256(path.read_bytes()).hexdigest() != pre['runtime_identity']['extension_sha256']:
        raise ValueError('Accepted native extension differs')
    spec = importlib.util.spec_from_file_location(path.stem, path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    native_runtime.load_native = lambda: native
    solution = Solution(ROOT / 'progen2/checkpoints/progen2-medium', ROOT / 'progen2/tokenizer.json', 'cuda:0')
    cases = json.loads((ROOT / 'public_test_data/public_cases.json').read_text())['loads']
    case = next(c for c in cases if c['id'] == load)
    with torch.inference_mode():
        samples, outputs = sample(solution, case, torch)
        write(out / 'outputs.json', outputs)
        if outputs != case['reference_outputs']:
            raise ValueError('Full sampled eager output differs from public reference')
        if not solution._fc_out_enabled:
            raise ValueError('Target routes not active')
        if solution._joined_projection.__func__ is not Joined._joined_projection:
            raise ValueError('Unexpected joined projection')
        batch = len(case['prefixes'])
        expected_attention = 'fused_attention' if batch == 8 else '_long_attention'
        if getattr(solution._attention_fn, '__name__', '') != expected_attention:
            raise ValueError('Unexpected attention')
        if any(p['fc_out'] is not solution._fixed_fc_out[i] for i, p in enumerate(solution._joined_parts)):
            raise ValueError('Unexpected fc_out binding')
        kernels = {name: metadata(k, out, batch, name) for name, k in
                   zip(('partial', 'finish'), solution._fixed_fc_out[0].compiled)}
        write(out / 'kernels.json', kernels)
        for name, digest in pre['candidate_kernels'][str(batch)].items():
            if kernels[name].get('hsaco', {}).get('sha256') != digest:
                raise ValueError('Split-K4 binary identity differs: ' + name)
        write(out / 'identity.json', identity(solution, torch))
        rows = []
        for position in POSITIONS[load]:
            item = samples[position]
            write(out / ('layout-%d.json' % position), {k: {'shape': list(v.shape),
                  'stride': list(v.stride()), 'dtype': str(v.dtype)} for k, v in item.items()})
            torch.save({k: v.cpu() for k, v in item.items()}, out / ('input-%d.pt' % position))
            reference = (item['reference_out'], item['reference_mlp'], item['reference_h'], item['reference_x'])
            if any(x.dtype != torch.float32 or not bool(torch.isfinite(x).all()) for x in reference):
                raise ValueError('Sampled branch or tail output is not finite FP32')
            keys, values = item['keys'], item['values']
            initial_keys, initial_values = keys.clone(), values.clone()
            expected_keys, expected_values = keys.clone(), values.clone()
            expected_keys[:, :, position].copy_(item['reference_k'])
            expected_values[:, :, position].copy_(item['reference_v'])

            def restore_kv():
                keys[:, :, position].copy_(initial_keys[:, :, position])
                values[:, :, position].copy_(initial_values[:, :, position])

            graphs = build_graphs(solution, item, torch)
            for arm, (graph, actual) in graphs.items():
                for trial in range(3):
                    restore_kv()
                    graph.replay()
                    torch.cuda.synchronize()
                    matches = [bool(torch.equal(x, y)) for x, y in zip(actual, reference)]
                    kv_matches = bool(torch.equal(keys, expected_keys) and torch.equal(values, expected_values))
                    write(out / ('check-%d-%s-%d.json' % (position, arm, trial)),
                          {'exact': matches, 'kv_exact': kv_matches})
                    if not all(matches) or not kv_matches:
                        raise ValueError('Graph output or KV differs from sampled real execution')
            for cycle in range(5):
                for arm in ('A', 'B', 'B', 'A'):
                    restore_kv()
                    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    start.record()
                    graphs[arm][0].replay()
                    end.record()
                    end.synchronize()
                    rows.append(dict(position=position, cycle=cycle, arm=arm, elapsed_ms=start.elapsed_time(end)))
                    write(out / 'samples.json', rows)
        write(out / 'result.json', dict(status='completed', load=load, layer=LAYER,
              positions=POSITIONS[load], sampling='full eager request; inputs at real layer and position',
              scope='one layer, fixed sampled state, Graph event span; not full generation',
              samples=rows, decision='DIAGNOSTIC_ONLY'))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--load', choices=tuple(POSITIONS), required=True)
    args = parser.parse_args()
    run(args.out, args.load)
