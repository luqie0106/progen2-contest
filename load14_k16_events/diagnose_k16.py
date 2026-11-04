#!/usr/bin/env python3
"""Diagnostic-only timing of the existing FP32 K16 route on complete requests."""
import argparse
from collections import defaultdict
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tarfile
import time
import traceback

BASE = '48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01'
ENTRY = 'load14_k16_events/diagnose_k16.py'
LOADS = {'load1_b1_l32_g256': (1, 32, 256), 'load4_b4_l512_g64': (4, 512, 64)}
REPEAT = 3


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8')


def summarize(samples, load_id):
    batch, _, _ = LOADS[load_id]
    buckets = defaultdict(list)
    for sample in samples:
        for row in sample['metrics']['iterations']:
            width = row['candidates'] + 1 if batch == 1 else row['matrix_rows'] // batch
            buckets[width].append(row)
    result = []
    for width, rows in sorted(buckets.items()):
        advanced = sum(part['advanced'] for row in rows for part in row.get('rows', [row]))
        stream = sum(row['model_stream_ms'] for row in rows)
        result.append(dict(width=width, rounds=len(rows), advanced_tokens=advanced,
                           route='single_graph' if batch == width == 1 else 'verifier',
                           model_stream_ms_per_round=stream / len(rows),
                           model_stream_ms_per_advanced_token=stream / advanced,
                           host_wall_ms_per_request={key: 1000 * sum(
                               row[key] for row in rows) / len(samples)
                               for key in ('iteration_wall_s', 'lookup_wall_s', 'model_enqueue_wall_s',
                                           'download_sync_wall_s', 'management_enqueue_wall_s')}))
    median = statistics.median
    return dict(load=load_id, observed_requests=len(samples),
                full_wall_ms_median=1000 * median(s['wall_s'] for s in samples),
                phases_wall_ms_median={key: 1000 * median(
                    s['metrics']['phases'][key] for s in samples)
                    for key in ('prefill_and_initial_state_wall_s', 'decode_wall_s')},
                widths=result)


def review(folder):
    from multi_token_full import check_metrics

    if (folder / 'exit-code.txt').read_text().strip() != '0':
        raise ValueError('The diagnostic stopped. Inspect run.log and failure.json.')
    evidence = read(folder / 'samples.json')
    load_id = evidence['case']['id']
    batch, length, count = LOADS[load_id]
    samples = evidence['samples']
    execution = read(folder / 'execution.json')
    native = read(folder / 'native.json')
    if (execution['base'] != BASE or execution['parent'] != BASE or execution['status']
            or execution['delta'] != 'A\t' + ENTRY or execution['load'] != load_id):
        raise ValueError('Unexpected execution identity')
    if native['sha256'] != native['accepted_sha256']:
        raise ValueError('Native library identity mismatch')
    if len(samples) != REPEAT:
        raise ValueError('Incomplete timed requests')
    for sample in samples:
        if sample['outputs'] != evidence['case']['reference_outputs'] or sample['route'] != 'multi-k16':
            raise ValueError('Token or dispatch mismatch')
        check_metrics(sample['metrics'], batch, length, count, 16)
        times = [sample['wall_s']] + [row['model_stream_ms'] for row in sample['metrics']['iterations']]
        if not all(math.isfinite(t) and t > 0 for t in times):
            raise ValueError('Missing or invalid event samples')
    summary = summarize(samples, load_id)
    if summary != read(folder / 'summary.json'):
        raise ValueError('Saved summary differs from the raw samples')
    return summary


def run(root, folder, work, load_id, native_path):
    import public_test as contest
    from cap288_effective_length.runtime import install_run_cache

    os.environ.update(CAP288_EFFECTIVE_RUN=str(work), TRITON_CACHE_DIR=str(work / 'triton'),
                      TORCHINDUCTOR_CACHE_DIR=str(work / 'inductor'),
                      PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0')
    install_run_cache()
    contest.configure_runtime()
    import torch
    from mlp_native import runtime as native_runtime
    from mlp_native_common import sha
    from mlp_native_environment import environment, require_runtime
    from multi_token_full import check_metrics

    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if not torch.version.hip or not torch.cuda.is_available():
        raise RuntimeError('Real HIP/DCU required')

    expected = read(root / 'fc_out_full/prerequisite.json')['runtime_identity']['extension_sha256']
    actual = sha(native_path)
    write(folder / 'native.json', dict(path=str(native_path), sha256=actual, accepted_sha256=expected))
    if actual != expected:
        raise ValueError('Pinned extension differs from the accepted SHA-256')
    spec = importlib.util.spec_from_file_location(native_path.stem, native_path)
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    native_runtime.load_native = lambda: native

    runtime = environment(torch)
    require_runtime(torch, runtime)
    if not str(runtime['arch']).startswith('gfx936'):
        raise RuntimeError('Require the gfx936 comparison device')
    write(folder / 'runtime.json', runtime)
    batch, length, count = LOADS[load_id]
    case = next(c for c in read(root / 'public_test_data/public_cases.json')['loads'] if c['id'] == load_id)
    if (case['batch_size'], case['prefix_tokens'], case['new_tokens']) != (batch, length, count):
        raise ValueError('Public load shape differs from the frozen diagnostic')
    assets = root / 'progen2'
    solution = contest.load_solution(root / 'submission', assets / 'checkpoints/progen2-medium',
                                     assets / 'tokenizer.json', 'cuda:0')
    if type(solution).__module__ != 'fc_out_integration.solution' or solution.candidate_k != 16:
        raise ValueError('Unexpected integration entry or verification width')
    if any(p.dtype != torch.float32 for p in solution.model.parameters()):
        raise ValueError('Expected FP32 model weights')
    source_files = {
        root / 'submission/solution.py',
        Path(inspect.getsourcefile(type(solution))),
        Path(inspect.getsourcefile(solution._verify)),
        Path(inspect.getsourcefile(solution._verify_rows)),
        Path(inspect.getsourcefile(solution._capture)),
        Path(inspect.getsourcefile(contest.load_solution)),
        Path(inspect.getsourcefile(type(solution.model.transformer))),
        assets / 'tokenizer.json',
    }
    write(folder / 'sources.json', {str(path.resolve()): sha(path) for path in sorted(source_files)})
    print('WARMUP', load_id, flush=True)
    warmup = case['warmup_prefixes']
    contest.validate_prefixes(solution.tokenizer, warmup, batch, length)
    contest.validate_prefixes(solution.tokenizer, case['prefixes'], batch, length)
    contest.validate_outputs(solution.generate(warmup, count), batch, count)
    solution.profile_iterations = True

    evidence = dict(case=case, samples=[])
    for index in range(REPEAT):
        solution.reset()
        torch.cuda.synchronize(solution.device)
        start = time.perf_counter()
        outputs = solution.generate(case['prefixes'], count)
        torch.cuda.synchronize(solution.device)
        elapsed = time.perf_counter() - start
        diagnostics = solution.route_diagnostics()
        evidence['samples'].append(dict(wall_s=elapsed, outputs=outputs, **diagnostics))
        write(folder / 'samples.json', evidence)
        if (outputs != case['reference_outputs'] or diagnostics['route'] != 'multi-k16'
                or solution._fc_out_enabled):
            raise ValueError('Complete public Token or actual dispatch mismatch')
        check_metrics(diagnostics['metrics'], batch, length, count, 16)
        print('SAMPLE', index + 1, load_id, elapsed, flush=True)
    write(folder / 'summary.json', summarize(evidence['samples'], load_id))
    # Cache inventory is distinct from the native library proven loaded above.
    write(folder / 'code-objects.json', {str(p.relative_to(work)): sha(p)
          for p in sorted(work.rglob('*.hsaco'))})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path.cwd())
    parser.add_argument('--review', type=Path)
    parser.add_argument('--load', choices=LOADS, default=next(iter(LOADS)))
    parser.add_argument('--native-so', type=Path)
    args = parser.parse_args()
    root = args.repo.resolve()
    sys.path[:0] = [str(root), str(root / 'tools')]
    if args.review:
        print(json.dumps(review(args.review), indent=2))
        return
    if not args.native_so:
        parser.error('--native-so is required for a device run')

    from run_storage import create_run_dir, set_run_permissions
    from contextlib import redirect_stdout, redirect_stderr

    work = create_run_dir(Path('/public/home/xdzs2026_b0651/results'), root)
    folder = work / 'k16-evidence'
    folder.mkdir()
    print('RUN_LOG', folder / 'run.log', flush=True)
    shutil.copyfile(__file__, folder / 'diagnose_k16.py')
    code = 1
    with (folder / 'run.log').open('w', encoding='utf-8', buffering=1) as log:
        with redirect_stdout(log), redirect_stderr(log):
            try:
                def git(*cmd):
                    return subprocess.check_output(['git', '-C', str(root), *cmd], text=True).strip()
                head = git('rev-parse', 'HEAD')
                status = git('status', '--porcelain', '--untracked-files=no')
                parent = git('rev-parse', 'HEAD^')
                delta = git('diff', '--name-status', BASE, head, '--')
                write(folder / 'execution.json', dict(head=head, parent=parent, base=BASE, delta=delta,
                      status=status, entry='submission/solution.py', load=args.load, repeats=REPEAT))
                if parent != BASE or delta != 'A\t' + ENTRY or status:
                    raise ValueError('Require the one diagnostic commit over the pinned integration')
                if Path(__file__).resolve() != root / ENTRY:
                    raise ValueError('Run the checked-in diagnostic from this checkout')
                run(root, folder, work, args.load, args.native_so.resolve())
                code = 0
            except BaseException:
                trace = traceback.format_exc()
                write(folder / 'failure.json', dict(traceback=trace))
                print(trace)
            (folder / 'exit-code.txt').write_text(str(code) + '\n')
    if code == 0:
        try:
            print(json.dumps(review(folder), indent=2))
        except BaseException:
            code = 1
            write(folder / 'failure.json', dict(traceback=traceback.format_exc()))
            (folder / 'exit-code.txt').write_text('1\n')
    set_run_permissions(work)
    archive = work.with_suffix('.tar')
    with tarfile.open(archive, 'w') as tar:
        tar.add(folder, arcname=work.name)
    archive.chmod(0o777)
    print('RESULT_DIRECTORY', folder)
    print('EVIDENCE_TAR', archive)
    return code


if __name__ == '__main__':
    sys.exit(main())