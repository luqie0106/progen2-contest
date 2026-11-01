#!/usr/bin/env python3
"""Frozen decode-only Phase 0/1. No search, candidate installation or promotion."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import sys
import tarfile
import traceback

from mlp_native_common import ROOT, git, sha, sources, write

REPORT = ROOT/'reports/mlp-native-decode-only'
ARCHIVE_SHA = '51cd4e8541a4cfa709383c23ddb248d840c72ffa7602d6c06a15d9956ec78071'
ROUTES = {'fc_in': {'1': 9751, '4': 9639, '8': 8957},
          'fc_out': {'1': 10354, '4': 8891, '8': 9465}}


def manifest():
    old = ROOT/'reports/mlp-native-session-7css55by/raw'
    plans = json.loads((old/'mlp-results.json').read_text())
    return dict(schema=1, candidate='mlp_native_decode_only', enabled_by_default=False,
        original_commit='d50eb49f7388d1c8a8d1173a7368a3eb58f41e0b',
        review_commit='91f387ad1bdc1602d07eeb5d94a8ac7af52be284',
        archive_sha256=ARCHIVE_SHA, previous_plans=[r['plan'] for r in plans],
        selected_routes=ROUTES, selection='Original Plan 0; fixed before new measurements',
        routing=dict(native='Nonempty actual layer_past AND sequence length 1 AND M in {1,4,8}; FP32 contiguous supported shapes',
                     fallback='All prefill, unknown context, unsupported layout/dtype/shape and other decode M: original ATen',
                     implementation='NOT_RUN: candidate deferred until Phase 1 risk clearance'),
        phase1=dict(repeats=20, rounds=3, roles=['fc_in','fc_out'],
                    coverage='All 48 original captures; all M including 2048; native fixed decode indices and native default -1',
                    threads=1, stream='One explicit device-0 stream; synchronize before execution, snapshot and comparison',
                    acceptance='Conservative stop on ANY same-path bit mismatch, nonfinite or tolerance failure; ATen variation does not excuse native',
                    numerical=dict(rtol=1e-4, atol=1e-5, purpose='Operator diagnostic only, not token acceptance'),
                    concurrency='Serial calls on one thread/stream. Concurrent handle sharing not tested or allowed.'),
        gate2=dict(cases=24, layers=[0,13,26], loads=['load1','load2','load3','load4'],
                   phases=['prefill','decode'], blocks=8, repeats=16,
                   changed='mlp_native_common.paired stable_positive; no threshold changes',
                   unchanged='B mean <= A mean * 1.01',
                   numerical='fc_in, activation, fc_out, MLP tolerance plus same-path repeat checks'),
        tokens=dict(loads=['B1/L32/G256','B8/L32/G256','B4/L32/G512','B4/L512/G64'],
                    requirement='100% complete token sequence equality A vs B and project reference'),
        benchmark=dict(warmup=3, repeat=5, order=['A','B','B','A'], blocks=8,
                       per_load='paired stable_positive', aggregate='geometric mean of four A/B speedups > 1; every load stable_positive',
                       timing='Existing unprofiled formal benchmark, unchanged'),
        evidence={'gate1.json': sha(old/'gate1.json'), 'mlp-results.json': sha(old/'mlp-results.json')})


def metrics(torch, a, b):
    from mlp_native_common import compare
    result = compare(torch, a, b)
    result['different_elements'] = int((a.contiguous().view(torch.int32) != b.contiguous().view(torch.int32)).sum())
    return result


def digest(t):
    return hashlib.sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def investigate(out, archive):
    # These variables must be set before importing Torch, not toggled per call.
    for key in ('PYTORCH_TUNABLEOP_ENABLED', 'PYTORCH_TUNABLEOP_TUNING'):
        if os.environ.get(key, '0') != '0':
            raise RuntimeError(key+' must be 0 before startup')
        os.environ[key] = '0'
    sys.path.insert(0, str(ROOT))
    import public_test as contest
    contest.configure_runtime()
    import torch
    from mlp_native_environment import environment, require_runtime
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    write(out/'environment.json', environment(torch))
    require_runtime(torch, environment(torch))
    if archive is None:
        from mlp_native_capture import capture
        with torch.inference_mode():
            solution, calls, weights = capture(out, torch, contest)
        saved = dict(calls=calls, weights=weights)
        del solution
        import gc
        gc.collect()
        torch.cuda.empty_cache()
        target = out/'real-calls.pt'
    else:
        saved, target = load_archive(torch, out, archive)
    return run_comparisons(torch, out, saved, target)


def load_archive(torch, out, archive):
    if sha(archive) != ARCHIVE_SHA:
        raise ValueError('Original archive hash mismatch')
    # Extract only the named tensor member, never extract arbitrary archive paths.
    target = out/'real-calls.pt'
    with tarfile.open(archive, 'r:gz') as tar:
        member = tar.getmember('session-7css55by/real-calls.pt')
        with tar.extractfile(member) as src, target.open('xb') as dst:
            import shutil
            shutil.copyfileobj(src, dst)
    original = json.loads((ROOT/'reports/mlp-native-session-7css55by/raw/capture.json').read_text())
    if sha(target) != original['sha256']:
        raise ValueError('Tensor member hash mismatch')
    saved = torch.load(target, map_location='cpu', weights_only=True)
    return saved, target


def run_comparisons(torch, out, saved, target):
    if len(saved['calls']) != 48:
        raise ValueError('Expected all 48 original captures')
    from mlp_native.runtime import load_native
    native = load_native()
    stream = torch.cuda.Stream(device=0)
    write(out/'native-api.json', dict(library=native.library(), version=native.version(),
        atomics='allowed, unchanged from original', threads=torch.get_num_threads(),
        interop_threads=torch.get_num_interop_threads(), stream=int(stream.cuda_stream)))
    safe = True
    rows = out/'comparisons.jsonl'
    with torch.inference_mode(), torch.cuda.stream(stream), rows.open('x') as log:
        for key, call in sorted(saved['calls'].items()):
            meta = call['meta']; role = meta['role']; m = meta['M']
            wb = saved['weights'][f'{meta["layer"]}:{role}']
            x = call['input'].to('cuda:0')
            w = wb['weight'].to('cuda:0'); b = wb['bias'].to('cuda:0')
            torch.cuda.synchronize()
            plan = native.LinearPlan(w, b, {})
            funcs = {'aten': lambda: torch.nn.functional.linear(x, w, b),
                     'native_default': lambda: plan.run(x, -1)}
            index = ROUTES[role].get(str(m))
            if index is not None:
                funcs['native_fixed'] = lambda: plan.run(x, index)
            inputs = dict(input_sha256=digest(x), weight_sha256=digest(w), bias_sha256=digest(b),
                          shape=list(x.shape), stride=list(x.stride()), dtype=str(x.dtype),
                          device=str(x.device), M=m, role=role, index=index)
            write(out/(key.replace(':','_')+'-inputs.json'), inputs)
            for round_id in range(3):
                first = {}; previous = {}
                for iteration in range(20):
                    outputs = {}
                    for name, fn in funcs.items():
                        torch.cuda.synchronize()
                        y = fn()
                        torch.cuda.synchronize()
                        # Own CPU storage before another call can touch any buffer.
                        snapshot = y.detach().cpu().clone()
                        torch.cuda.synchronize()
                        outputs[name] = snapshot
                        first.setdefault(name, snapshot)
                        pairs = [('same_path_first', first[name]),
                                 ('same_path_previous', previous.get(name, snapshot))]
                        if name != 'aten': pairs.append(('cross_implementation', outputs['aten']))
                        for kind, reference in pairs:
                            result = metrics(torch, reference, snapshot)
                            row = dict(capture=key, round=round_id, iteration=iteration,
                                       path=name, comparison=kind, output_sha256=digest(snapshot), **result)
                            log.write(json.dumps(row, allow_nan=False)+'\n'); log.flush()
                            anomaly = not result['passed'] or (kind.startswith('same_path') and not result['bitwise_equal'])
                            if anomaly:
                                safe = False
                                # One independent minimal repro per capture/path/kind;
                                # all subsequent differences remain in the raw log.
                                repro = out/(key.replace(':','_')+'-'+name+'-'+kind+'-repro.pt')
                                if not repro.exists():
                                    torch.save(dict(input=x.cpu(), weight=w.cpu(), bias=b.cpu(),
                                        reference=reference, output=snapshot, metadata=inputs, row=row), repro)
                        previous[name] = snapshot
                # Preserve first/last snapshots even when comparisons pass.
                torch.save(dict(first=first, last=previous), out/(key.replace(':','_')+f'-round{round_id}-outputs.pt'))
            del plan, x, w, b
    return dict(status='PASS' if safe else 'BLOCKED', risk_clearance=safe,
        reason='All conservative checks passed; hardware memory/race sanitizer not run' if safe else
               'Variation or numerical anomaly requires investigation; no performance promotion',
        comparisons_sha256=sha(rows), tensor_sha256=sha(target))


def report(out, state):
    write(out/'state.json', state)
    lines = ['# MLP Native Decode-only — execution status', '',
             f'- Branch: `{state["branch"]}`; source HEAD: `{state["commit"]}`.',
             '- Fixed hypothesis: native FP32 GEMM only in actual decode M=1/4/8; all prefill remains ATen.',
             '- Baseline: qkv_fp32_optimized (not submission or joint-QK entry).',
             '- Original evidence and failed plans are preserved unchanged.', '', '| Phase | Status |', '|---|---|']
    lines += [f'| {k} | {v} |' for k,v in state['phases'].items()]
    lines += ['', '## Investigation and decision', '', state['reason'], '',
        '- Prior evidence: fc_out 3648/3648 repeat checks non-bitwise; root cause remains unresolved.',
        '- Native bias buffer is initialized before beta=1 GEMM; atomics are allowed. Neither fact proves safety or causality.',
        '- This harness separates same-path first/previous errors from ATen/native cross-errors, stores every comparison and minimal anomaly inputs.',
        '- Any same-path variation (including ATen) blocks automatic clearance. No allclose substitution for token or bitwise requirements.',
        '- No memory/race sanitizer was executed. An observed PASS is not proof that all possible races are absent.',
        '- Gate2: NOT_RUN. All 24 cases, including M=128/256/2048 prefill, remain mandatory.',
        '- Candidate implementation, routing proof, full-token equality, ABBA speedups and profiler: NOT_RUN, pending Phase 1 clearance.',
        '- No integration recommendation. No measured model speedup.',
        '- Final classification: UNASSIGNED (blocked; none of the five measured outcomes is supported).',
        '', '## Evidence', '', f'- This execution: `{out}`.',
        '- Frozen configuration: `manifest.json`; source/environment identity: `identity.json`.',
        '- Historical review: `reports/mlp-native-session-7css55by/REVIEW.md`.',
        '- Original archive: `data/session-7css55by.all.tar.gz` (never overwritten).']
    (out/'REPORT.md').write_text('\n'.join(lines)+'\n')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--archive', type=Path, default=ROOT/'data/session-7css55by.all.tar.gz')
    p.add_argument('--preflight-only', action='store_true')
    p.add_argument('--fresh-capture', action='store_true', help='Capture real inputs on this server; no original archive required')
    p.add_argument('--report', type=Path, help='Publish generated report to a new path; never overwrite')
    args = p.parse_args(); out = args.out.resolve(); out.mkdir(parents=True, exist_ok=False)
    write(out/'manifest.json', manifest())
    state = dict(branch=git('branch','--show-current'), commit=git('rev-parse','HEAD'),
                 phases={'Phase 0': 'PASS', 'Phase 1': 'BLOCKED', **{f'Phase {i}':'NOT_RUN' for i in range(2,7)}},
                 reason='Preflight only; no real HIP/DCU execution. Phase 1 blocks all later stages.')
    source_hashes = sources()
    source_hashes['tools/mlp_decode_investigate.py'] = sha(Path(__file__))
    write(out/'identity.json', dict(commit=state['commit'], branch=state['branch'],
        git_status=git('status','--porcelain'), sources=source_hashes,
        manifest_sha256=sha(out/'manifest.json'), platform=platform.platform(), python=sys.version))
    try:
        if not args.preflight_only:
            result = investigate(out, None if args.fresh_capture else args.archive)
            write(out/'phase1.json', result)
            state['phases']['Phase 1'] = result['status']; state['reason'] = result['reason']
    except Exception as exc:
        state['reason'] = 'Phase 1 BLOCKED: '+str(exc)
        write(out/'error.json', dict(error=str(exc), traceback=traceback.format_exc()))
    finally:
        report(out, state)
        if args.report:
            with args.report.open('x') as published:
                published.write((out/'REPORT.md').read_text())
    return 0 if args.preflight_only or state['phases']['Phase 1']=='PASS' else 2


if __name__ == '__main__':
    sys.exit(main())
