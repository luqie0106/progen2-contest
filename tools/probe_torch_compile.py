#!/usr/bin/env python3
"""Execute Inductor FP32 kernels and actual ProGen source scopes; no weights needed."""
import argparse
import copy
import json
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import torch
from torch_compile.core import Session, Settings, environment, install, synchronize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--scope', choices=('primitive', 'rope', 'compile-gelu', 'compile-mlp',
                                          'compile-attention', 'compile-block'), default='primitive')
    parser.add_argument('--mode', choices=('default', 'reduce-overhead'), default='default')
    parser.add_argument('--dynamic', choices=('auto', 'true', 'false'), default='auto')
    parser.add_argument('--real-width', action='store_true', help='Use medium E=1536,H=16,D=96; short sequences')
    parser.add_argument('--instances', type=int, default=1, help='Independent Block instances sharing compiled code')
    parser.add_argument('--quiet', action='store_true', help='Print stage progress instead of each tensor comparison')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args()
    if args.instances < 1:
        parser.error('--instances must be positive')
    if args.instances != 1 and args.scope in ('primitive', 'rope'):
        parser.error('--instances only applies to module scopes')
    args.report.parent.mkdir(parents=True, exist_ok=True)
    data = dict(environment(), arguments={k: str(v) for k, v in vars(args).items()},
                purpose='tensor_diagnostic_not_generation_acceptance', status='running', calls=[])
    session = None
    try:
        torch.set_num_threads(1)
        torch.manual_seed(23)
        device = torch.device(args.device)
        data['device'] = str(device)
        if device.type == 'cuda':
            data['device_name'] = torch.cuda.get_device_name(device)
            data['device_properties'] = str(torch.cuda.get_device_properties(device))
        data['build_config'] = torch.__config__.show()
        session = Session(Settings(args.scope if args.scope.startswith('compile-') else 'compile-gelu',
                                   args.mode, args.dynamic))
        with torch.inference_mode():
            if args.scope == 'primitive':
                def fn(x):
                    return torch.sin(x) * x + torch.cos(x)
                compiled = session.compile(fn, 'primitive_fp32')
                for batch in (1, 2, 1):
                    x = torch.randn(batch, 8, 96, device=device)
                    run(data, session, device, lambda: fn(x), lambda: compiled(x), f'primitive_B{batch}')
            elif args.scope == 'rope':
                from torch_compile.fixtures import definitions
                ns, config = definitions(args.real_width)
                fn = ns['apply_rotary_pos_emb']
                compiled = session.compile(fn, 'original_apply_rotary_pos_emb')
                for batch, length, offset in ((1, 8, 0), (1, 1, 8), (2, 3, 9), (1, 8, 0)):
                    x = torch.randn(batch, length, config.num_attention_heads, config.rotary_dim, device=device)
                    sincos = ns['fixed_pos_embedding'](x, seq_len=offset + length)
                    run(data, session, device, lambda: fn(x, sincos, offset),
                        lambda: compiled(x, sincos, offset), f'rope_B{batch}_L{length}_offset{offset}')
            else:
                from torch_compile.fixtures import definitions
                ns, config = definitions(args.real_width)
                reference = torch.nn.ModuleList([ns['ProGenBlock'](config)
                                                 for _ in range(args.instances)]).eval().to(device)
                candidate = copy.deepcopy(reference)
                state_keys = list(candidate.state_dict())
                install(candidate, session)
                assert list(candidate.state_dict()) == state_keys
                # Trap accidental SDPA calls in eager/traced paths. Inductor FX
                # pattern replacement is also disabled in Session.
                from unittest.mock import patch
                def forbidden_sdpa(*args, **kwargs):
                    raise AssertionError('SDPA is forbidden')
                with patch('torch.nn.functional.scaled_dot_product_attention', new=forbidden_sdpa):
                    for batch in (1, 2, 1):
                        if args.quiet:
                            print(f'[scope] batch={batch}, instances={args.instances}', flush=True)
                        ref_caches = [None] * args.instances
                        opt_caches = [None] * args.instances
                        for length in (8, 1, 1, 3):
                            for index, (ref_block, opt_block) in enumerate(zip(reference, candidate)):
                                ref_kv, opt_kv = ref_caches[index], opt_caches[index]
                                x = torch.randn(batch, length, config.hidden_size, device=device)
                                expected, actual = run(
                                    data, session, device,
                                    lambda: ref_block(x, layer_past=ref_kv, use_cache=True),
                                    lambda: opt_block(x, layer_past=opt_kv, use_cache=True),
                                    f'instance{index}_B{batch}_Q{length}_K{(0 if ref_kv is None else ref_kv[0].size(-2)) + length}')
                                ref_caches[index], opt_caches[index] = expected[1], actual[1]
                                if args.scope != 'compile-block':
                                    for a, b in zip(expected[1], actual[1]):
                                        torch.testing.assert_close(a, b, rtol=0, atol=0)
                for key, value in reference.state_dict().items():
                    torch.testing.assert_close(value, candidate.state_dict()[key], rtol=0, atol=0)
        if (not any(e['status'] == 'compiled' for e in session.events)
                or any(e['status'] == 'failed' for e in session.events)):
            raise RuntimeError('No successful Inductor compilation was observed')
        data['status'] = 'passed'
    except BaseException:
        data['status'] = 'failed'
        data['traceback'] = traceback.format_exc()
        raise
    finally:
        if session is not None:
            data['compile'] = session.snapshot()
        args.report.write_text(json.dumps(data, indent=2, default=str) + '\n')
        print(f"Probe {data['status']}: {args.report}", flush=True)


def run(data, session, device, eager, compiled, label):
    expected = eager()
    synchronize(device)
    before = len(session.events)
    session.call_context = dict(phase='tensor_probe', case=label)
    start = time.perf_counter()
    try:
        actual = compiled()
        synchronize(device)
        elapsed = time.perf_counter() - start
    finally:
        session.call_context = None
    from torch.utils._pytree import tree_flatten
    lefts, left_spec = tree_flatten(expected)
    rights, right_spec = tree_flatten(actual)
    assert left_spec == right_spec
    errors = []
    for left, right in zip(lefts, rights):
        if not isinstance(left, torch.Tensor):
            assert left == right
            continue
        assert left.dtype == right.dtype == torch.float32
        errors.append((left - right).abs().max().item())
        torch.testing.assert_close(left, right, rtol=2e-5, atol=2e-6)
    row = dict(label=label, elapsed_s=elapsed, backend_event_range=[before, len(session.events)],
               new_backend_invocations=len(session.events) - before,
               backend_compile_s=sum(e['duration_s'] for e in session.events[before:]),
               max_abs_error=max(errors), status='passed')
    data['calls'].append(row)
    if data['arguments']['quiet'] != 'True':
        print(json.dumps(row), flush=True)
    return expected, actual


if __name__ == '__main__':
    main()
