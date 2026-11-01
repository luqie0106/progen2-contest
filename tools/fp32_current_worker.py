#!/usr/bin/env python3
"""Run the unchanged official entry; record identity/output only outside timing."""
import argparse
import inspect
import json
import os
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import public_test as contest


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def differences(outputs, reference):
    return [dict(batch_index=b, token_index=t, actual=a, expected=e)
            for b, (actual, expected) in enumerate(zip(outputs, reference))
            for t, (a, e) in enumerate(zip(actual, expected)) if a != e]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--mode', choices=['bench', 'profile'], required=True)
    p.add_argument('--entry', choices=['baseline', 'qkv_fp32_optimized'], required=True)
    p.add_argument('--load')
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    original_load, original_validate = contest.load_solution, contest.validate_outputs
    checks = []

    def load(*a, **kw):
        solution = original_load(*a, **kw)
        import torch
        if args.entry == 'qkv_fp32_optimized':
            from qkv_combination_worker import identity
            observed = identity(solution, args.entry)
        else:
            observed = dict(entry=args.entry, metadata=solution.metadata,
                            parameter_dtypes=sorted({str(v.dtype) for v in solution.model.parameters()}))
            if observed['parameter_dtypes'] != ['torch.float32']:
                raise ValueError('Baseline is not FP32')
        observed.update(pid=os.getpid(), torch=torch.__version__, hip=torch.version.hip,
                        device=torch.cuda.get_device_name(solution.device),
                        torch_config=torch.__config__.show(), model_dir=str(solution.model_dir),
                        model_config=solution.model.config.to_dict())
        write(args.out / 'runtime.json', observed)
        return solution

    def validate(value, batch, tokens):
        result = original_validate(value, batch, tokens)
        frame = inspect.currentframe().f_back
        local = frame.f_locals
        context = None
        if frame.f_code.co_filename == str(ROOT / 'tools/benchmark_inference.py'):
            if local.get('outputs') is value and 'elapsed' in local:
                context = dict(load=local['load_id'], run=local['index'] + 1,
                               time_s=local['elapsed'], reference=local['reference'])
        elif frame.f_code.co_name == 'compare_outputs' and frame.f_code.co_filename == str(ROOT / 'tools/profile_inference.py'):
            parent = frame.f_back.f_locals
            context = dict(load=parent['row']['id'], run=len(checks) + 1,
                           reference=[x[:tokens] for x in local['reference']])
        del frame
        if context is not None:
            reference = context.pop('reference')
            diff = differences(result, reference)
            context.update(outputs=result, differences=diff, same=batch*tokens-len(diff), total=batch*tokens)
            checks.append(context)
            write(args.out / 'outputs.json', checks)
            if diff:
                raise RuntimeError('Token mismatch: exact zero-based positions saved in outputs.json; stopping')
        return result

    contest.load_solution, contest.validate_outputs = load, validate
    tool = 'benchmark_inference.py' if args.mode == 'bench' else 'profile_inference.py'
    argv = [str(ROOT / 'tools' / tool), '--submission', args.entry,
            '--output-root', str(args.out / 'raw')]
    if args.mode == 'bench':
        argv += ['--warmup', '3', '--repeat', '5', '--measurement-timestamps']
    else:
        if not args.load:
            p.error('--load is required for profiling')
        argv += ['--load', args.load, '--profile-tokens', '8', '--measure-unprofiled',
                 '--activities', 'cpu+cuda', '--module-scopes', '--module-report', '--trace']
    write(args.out / 'command.json', dict(worker_argv=sys.argv, official_argv=[sys.executable] + argv))
    sys.argv = argv
    runpy.run_path(argv[0], run_name='__main__')
    expected = 20 if args.mode == 'bench' else 2
    if len(checks) != expected:
        raise ValueError(f'Output capture incomplete: {len(checks)} != {expected}')


if __name__ == '__main__':
    main()
