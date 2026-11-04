#!/usr/bin/env python3
"""Diagnostic-only timings of actual Load1/4 K16 verification calls."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
BASE = '48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01'
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
from run_storage import create_run_dir, set_run_permissions


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + '\n')


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def summarize(rows):
    total = sum(r['verify_ms'] for r in rows)
    joined = sum(sum(r['joined_ms']) for r in rows)
    sdpa = sum(sum(r['sdpa_ms']) for r in rows)
    return dict(calls=len(rows), widths=dict(sorted(Counter(str(r['width']) for r in rows).items(), key=lambda x: int(x[0]))),
                verify_stream_ms=total, joined_intervals_ms=joined, sdpa_intervals_ms=sdpa,
                remaining_interval_ms=total-joined-sdpa,
                joined_fraction=joined/total if total else None,
                sdpa_fraction=sdpa/total if total else None)


def check(run):
    data = json.loads((run / 'result.json').read_text())
    cases = json.loads((ROOT / 'public_test_data/public_cases.json').read_text())['loads']
    from tools.multi_token_full import check_metrics
    if data['status'] != 'completed' or data['base'] != BASE:
        raise ValueError('Incomplete diagnostic or wrong base')
    if set(data['loads']) != {'load1', 'load4'}:
        raise ValueError('Missing target load')
    for name, case in (('load1', cases[0]), ('load4', cases[3])):
        load = data['loads'][name]
        if not load['warmup_exact'] or not load['instrumented_exact'] or load['route'] != 'multi-k16':
            raise ValueError(name + ': output/route gate failed')
        if load['outputs'] != case['reference_outputs']:
            raise ValueError(name + ': saved reference output mismatch')
        check_metrics(load['metrics'], case['batch_size'], case['prefix_tokens'], case['new_tokens'], 16)
        rows = load['calls']
        if not rows:
            raise ValueError(name + ': no verification calls')
        for row in rows:
            if not (1 <= row['width'] <= 17 and math.isfinite(row['verify_ms']) and row['verify_ms'] > 0):
                raise ValueError(name + ': invalid verification interval')
            if len(row['joined_ms']) != 27 or len(row['sdpa_ms']) != 27:
                raise ValueError(name + ': unexpected layer event counts')
            if any(not math.isfinite(x) or x < 0 for x in row['joined_ms'] + row['sdpa_ms']):
                raise ValueError(name + ': invalid event duration')
            if sum(row['joined_ms']) + sum(row['sdpa_ms']) > row['verify_ms'] * 1.01 + 0.01:
                raise ValueError(name + ': non-additive intervals')
        actual = summarize(rows)
        if actual != load['summary']:
            raise ValueError(name + ': summary differs from raw events')
    return {'offline_check': 'PASS', 'scope': 'instrumented real-request verifier intervals, not benchmark performance',
            'summaries': {name: item['summary'] for name, item in data['loads'].items()}}


def worker(run):
    os.environ['CAP288_EFFECTIVE_RUN'] = str(run)
    os.environ['PYTORCH_TUNABLEOP_ENABLED'] = '0'
    os.environ['PYTORCH_TUNABLEOP_TUNING'] = '0'
    os.environ['PROGEN_QK_JOINT_ROPE'] = '1'
    os.environ['PROGEN_QKV_GROUPED'] = '1'
    os.environ['TRITON_CACHE_DIR'] = str(run / 'triton')
    os.environ['TORCHINDUCTOR_CACHE_DIR'] = str(run / 'inductor')
    from cap288_effective_length.runtime import install_run_cache
    install_run_cache()
    import public_test as contest
    contest.configure_runtime()
    import torch
    import torch.nn.functional as F
    import cross_module_gemm.core as core
    from mlp_native_environment import environment, require_runtime
    from mlp_native.runtime import load_native
    from tools.multi_token_full import check_metrics

    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    before = environment(torch)
    require_runtime(torch, before)
    if not str(before['arch']).startswith('gfx936'):
        raise RuntimeError('Expected real gfx936')
    write(run / 'environment-before.json', before)
    cases = json.loads((ROOT / 'public_test_data/public_cases.json').read_text())['loads']
    selected = [('load1', cases[0]), ('load4', cases[3])]
    solution = contest.load_solution(ROOT / 'submission', ROOT / 'progen2/checkpoints/progen2-medium',
                                     ROOT / 'progen2/tokenizer.json', 'cuda:0')
    if any(p.dtype != torch.float32 for p in solution.model.parameters()):
        raise ValueError('Model parameters must be FP32')
    native = Path(load_native().__file__).resolve()
    write(run / 'runtime.json', {'native_path': str(native), 'native_sha256': sha(native),
        'model_parameters_fp32': True, 'metadata': solution.metadata})
    result = {'status': 'running', 'base': BASE, 'loads': {},
              'limitations': ['Diagnostic CUDA event intervals include host submission gaps and event overhead.',
                'Remaining interval includes other work, stream gaps and instrumentation; it is not an operator attribution.',
                'One real request per target load; no candidate comparison or performance claim.',
                'B1 graph fallback calls are outside verification intervals.']}
    write(run / 'result.json', result)
    orig_project, orig_sdpa = core.project, F.scaled_dot_product_attention
    active = [None]

    def instrument(fn, key):
        def call(*args, **kwargs):
            current = active[0]
            if current is None:
                return fn(*args, **kwargs)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            output = fn(*args, **kwargs)
            end.record()
            current[key].append((start, end))
            return output
        return call

    def wrap_verify(fn):
        def call(inputs, *args, **kwargs):
            row = {'width': int(inputs.shape[1]), 'joined': [], 'sdpa': []}
            row['start'], row['end'] = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            row['start'].record()
            active[0] = row
            try:
                output = fn(inputs, *args, **kwargs)
            finally:
                active[0] = None
                row['end'].record()
                pending.append(row)
            return output
        return call

    for name, case in selected:
        if (case['batch_size'], case['new_tokens']) != ((1, 256) if name == 'load1' else (4, 64)):
            raise ValueError('Unexpected public case order or shape')
        solution.reset()
        warm = contest.validate_outputs(solution.generate(case['prefixes'], case['new_tokens']),
                                        case['batch_size'], case['new_tokens'])
        if warm != case['reference_outputs']:
            raise ValueError(name + ': warmup reference mismatch')
        solution.reset()
        pending = []
        method = '_verify' if name == 'load1' else '_verify_rows'
        original_verify = getattr(solution, method)
        try:
            setattr(solution, method, wrap_verify(original_verify))
            core.project = instrument(orig_project, 'joined')
            F.scaled_dot_product_attention = instrument(orig_sdpa, 'sdpa')
            outputs = contest.validate_outputs(solution.generate(case['prefixes'], case['new_tokens']),
                                               case['batch_size'], case['new_tokens'])
        finally:
            setattr(solution, method, original_verify)
            core.project, F.scaled_dot_product_attention = orig_project, orig_sdpa
        torch.cuda.synchronize()
        diagnostic = solution.route_diagnostics()
        if outputs != case['reference_outputs']:
            raise ValueError(name + ': instrumented reference mismatch')
        check_metrics(diagnostic['metrics'], case['batch_size'], case['prefix_tokens'], case['new_tokens'], 16)
        calls = [dict(width=r['width'], verify_ms=r['start'].elapsed_time(r['end']),
                      joined_ms=[a.elapsed_time(b) for a, b in r['joined']],
                      sdpa_ms=[a.elapsed_time(b) for a, b in r['sdpa']]) for r in pending]
        result['loads'][name] = dict(warmup_exact=True, instrumented_exact=True, route=diagnostic['route'],
                                      outputs=outputs, metrics=diagnostic['metrics'], calls=calls,
                                      summary=summarize(calls))
        write(run / 'result.json', result)
        print(name, json.dumps(result['loads'][name]['summary']), flush=True)
    write(run / 'environment-after.json', environment(torch))
    result['status'] = 'completed'
    write(run / 'result.json', result)
    write(run / 'offline-check.json', check(run))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', type=Path)
    parser.add_argument('--check', type=Path)
    args = parser.parse_args()
    if args.check:
        print(json.dumps(check(args.check), indent=2))
        return 0
    if args.worker:
        worker(args.worker)
        return 0
    run = create_run_dir(Path('/public/home/xdzs2026_b0651/results'), ROOT)
    archive = run.with_suffix('.tar')
    code = 1
    try:
        head = git('rev-parse', 'HEAD')
        status = git('status', '--porcelain')
        tracked_status = git('status', '--porcelain', '--untracked-files=no')
        write(run / 'identity.json', {'head': head, 'branch': git('branch', '--show-current'),
              'base': BASE, 'status': status, 'tracked_status': tracked_status,
              'sources_sha256': {p: sha(ROOT / p) for p in (
                  'submission/solution.py', 'fc_out_integration/solution.py',
                  'load14_multi_token_attention/solution.py', 'multi_token_verification/solution.py',
                  'multi_token_verification/batched.py', 'multi_token_verification/lookup.py',
                  'cross_module_gemm/core.py', 'public_test.py',
                  'public_test_data/public_cases.json', 'load14_k16_cost/run.py')}})
        subprocess.run(['git', '-C', str(ROOT), 'merge-base', '--is-ancestor', BASE, head], check=True)
        if tracked_status:
            raise ValueError('Tracked files are modified; inspect identity.json before running')
        with (run / 'run.log').open('w') as log:
            proc = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()), '--worker', str(run)],
                                  cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        code = proc.returncode
        if code:
            print((run / 'run.log').read_text()[-12000:], flush=True)
        else:
            print(json.dumps(check(run), indent=2), flush=True)
    except BaseException:
        (run / 'failure.txt').write_text(traceback.format_exc())
        traceback.print_exc()
        code = 1
    finally:
        write(run / 'compiled-artifacts.json', {str(p.relative_to(run)): sha(p) for p in run.rglob('*')
              if p.is_file() and not p.is_symlink() and p.suffix in ('.so', '.hsaco')})
        (run / 'exit-code.txt').write_text(str(code) + '\n')
        set_run_permissions(run)
        with tarfile.open(archive, 'w', dereference=False) as tar:
            tar.add(run, arcname=run.name)
        archive.chmod(0o777)
        print('RESULT_DIRECTORY', run, flush=True)
        print('EVIDENCE_TAR', archive, flush=True)
    return code


if __name__ == '__main__':
    sys.exit(main())
