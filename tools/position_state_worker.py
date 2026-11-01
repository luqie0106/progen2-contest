#!/usr/bin/env python3
"""Record identity/outputs and stop at the first mismatch; official timing stays intact."""
import argparse
import hashlib
import inspect
import json
from pathlib import Path
import runpy
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import public_test as contest
from fp32_current_worker import differences


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def model_config_record(config):
    # Compare the same representation that runtime.json preserves. In particular,
    # Transformers' integer id2label keys become strings when JSON is written.
    return json.loads(json.dumps(config.to_dict()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--mode', choices=['numerical', 'bench', 'profile'], required=True)
    p.add_argument('--entry', choices=['qkv_fp32_optimized', 'position_state_cache'], required=True)
    p.add_argument('--load')
    p.add_argument('--trace', action='store_true')
    p.add_argument('--numerical-session', type=Path)
    args = p.parse_args()
    if args.mode != 'numerical':
        if args.numerical_session is None:
            p.error('Performance/profile modes require --numerical-session')
        from run_position_state import verify_numerical_gate, source_identity
        gate = json.loads((args.numerical_session/'numerical_gate.json').read_text())
        assert gate['source_identity'] == source_identity(), 'Numerical gate source changed'
        verify_numerical_gate(args.numerical_session)
    args.out.mkdir(parents=True, exist_ok=False)
    checks = []
    original_load, original_validate = contest.load_solution, contest.validate_outputs

    def load(*a, **kw):
        solution = original_load(*a, **kw)
        import torch
        from qkv_combination_worker import identity
        # Both entries must carry exactly the same existing QKV/RoPE/SDPA/GELU composition.
        observed = identity(solution, 'qkv_fp32_optimized')
        source = Path(inspect.getsourcefile(type(solution.model.transformer))).resolve()
        observed.update(entry=args.entry, model_class_file=str(source),
                        model_class_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                        model_config=model_config_record(solution.model.config))
        # Preserve actual identity even when a later compatibility check fails.
        write(args.out / 'runtime.json', observed)
        expected = ROOT/'progen2/models/progen/modeling_progen.py'
        assert observed['model_class_sha256'] == hashlib.sha256(expected.read_bytes()).hexdigest(), 'Loaded model source differs from reviewed repository source'
        cached = args.entry == 'position_state_cache'
        assert bool(getattr(solution.model.transformer, 'position_state_cache', None)) == cached
        if cached:
            assert 'arange' not in solution.model.transformer.forward.__func__.__code__.co_names
        if args.mode != 'numerical':
            side = 'B' if cached else 'A'
            reference = json.loads((args.numerical_session/f'numerical-{side}/runtime.json').read_text())
            for key in ('torch','hip','device','model_class_sha256','model_config'):
                assert observed[key] == reference[key], ('Numerical/performance runtime differs', key)
        return solution

    def capture(outputs, reference, load_id, run, elapsed=None):
        batch, tokens = len(reference), len(reference[0])
        value = original_validate(outputs, batch, tokens)
        diff = differences(value, reference)
        row = dict(load=load_id, run=run, outputs=value, differences=diff,
                   first_difference=diff[0] if diff else None,
                   same=batch*tokens-len(diff), total=batch*tokens)
        if elapsed is not None:
            row['time_s'] = elapsed
        checks.append(row)
        write(args.out / 'outputs.json', checks)
        if diff:
            raise RuntimeError('NUMERICAL_FAILURE: full outputs and zero-based differing positions saved; no further performance work')
        return value

    def validate(value, batch, tokens):
        result = original_validate(value, batch, tokens)
        frame = inspect.currentframe().f_back
        local = frame.f_locals
        if frame.f_code.co_filename == str(ROOT / 'tools/benchmark_inference.py'):
            if local.get('outputs') is value and 'elapsed' in local:
                capture(result, local['reference'], local['load_id'], local['index']+1, local['elapsed'])
        elif frame.f_code.co_name == 'compare_outputs' and frame.f_code.co_filename == str(ROOT / 'tools/profile_inference.py'):
            parent = frame.f_back.f_locals
            capture(result, [s[:tokens] for s in local['reference']], parent['row']['id'], len(checks)+1)
        del frame
        return result

    contest.load_solution, contest.validate_outputs = load, validate
    if args.mode == 'numerical':
        contest.configure_runtime()
        import torch
        from tokenizers import Tokenizer
        if not torch.cuda.is_available() or not torch.version.hip:
            raise RuntimeError('Real HIP required for full contest generation')
        tokenizer_path = ROOT / 'progen2/tokenizer.json'
        tokenizer = Tokenizer.from_file(str(tokenizer_path))
        solution = load(ROOT/args.entry, ROOT/'progen2/checkpoints/progen2-medium', tokenizer_path, 'cuda:0')
        cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
        for case in cases:
            b, length, tokens = (int(case[k]) for k in ('batch_size', 'prefix_tokens', 'new_tokens'))
            contest.validate_prefixes(tokenizer, case['prefixes'], b, length)
            reference = original_validate(case['reference_outputs'], b, tokens)
            solution.reset()
            outputs = solution.generate(case['prefixes'], tokens)
            capture(outputs, reference, case['id'], 1)
        write(args.out/'result.json', dict(status='passed', full_workloads=4, checks=checks))
        return

    tool = 'benchmark_inference.py' if args.mode == 'bench' else 'profile_inference.py'
    argv = [str(ROOT/'tools'/tool), '--submission', args.entry, '--output-root', str(args.out/'raw')]
    if args.mode == 'bench':
        argv += ['--warmup', '3', '--repeat', '5', '--measurement-timestamps']
    else:
        if not args.load:
            p.error('profile requires --load')
        argv += ['--load', args.load, '--profile-tokens', '8', '--activities', 'cpu+cuda',
                 '--measure-unprofiled', '--module-scopes', '--module-report']
        if args.trace:
            argv += ['--trace']
    write(args.out/'command.json', dict(worker_argv=sys.argv, official_argv=[sys.executable]+argv))
    sys.argv = argv
    runpy.run_path(argv[0], run_name='__main__')
    assert len(checks) == (20 if args.mode == 'bench' else 2), 'Incomplete output capture'


if __name__ == '__main__':
    main()
