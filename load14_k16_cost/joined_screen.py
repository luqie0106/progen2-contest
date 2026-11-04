#!/usr/bin/env python3
"""Bounded width-17 Joined screen; advance to generation only if operator gate passes."""
import argparse
import importlib.util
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

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
from run_storage import create_run_dir, set_run_permissions
from load14_k16_cost.run import BASE, git, sha, write

POLICY = dict(shapes=[[1, 17], [4, 17]], operator_order=['A1', 'B1', 'B2', 'A2'],
              operator_repetitions=20, operator_gate='Both mirrored pairs reduce mean event time by at least 2% for both shapes',
              generation_order=['A1', 'B1', 'B2', 'A2'], warmups=3, samples_per_load=5,
              generation_gate='Each target load: pooled mean and both mirrored means improve; complete outputs exact',
              accuracy='FP32; finite and allclose rtol=1e-5 atol=1e-5 at joined operator; exact full public outputs',
              no_retry=True, profiler=False,
              scope='Only observed width 17 verifier Joined; all other widths and paths unchanged')
PRIOR_SHA = {
    'screen.json': '45a8758ff38936e6ea36935b750ba0a19af838ec4d7dd2a22920323a5708ce4a',
    'identity.json': '86ecf2eccffddc3d748d6b388021477143dd925e55e3e57508fefb45774b1aa0',
    'compiled-artifacts.json': '5ddc7d7f8b69e4c698954b7d42f6b161481a1e9551d04768f1ebe26ebb1633cd',
    'runtime.json': '41e27194b0daea9145e6b7ae49b3ca543fdd3b6d1767ffb9fa84e2b9f60ea484',
}
PRIOR_WRAPPER_SHA = {
    '(1, 17, 1536)': '26c48186d90276f1423f155efc719c6be30e538277925bdc6806f571c7c403ca',
    '(4, 17, 1536)': '0a611faa7ebc22cc89768e896ad7ab1207874a3dd06de7617a580f69d82b6da6',
}


def mean(xs):
    return statistics.mean(xs)


def paired(samples, threshold):
    pairs = [mean(samples['B1']) < (1-threshold)*mean(samples['A1']),
             mean(samples['B2']) < (1-threshold)*mean(samples['A2'])]
    a = mean(samples['A1'] + samples['A2'])
    b = mean(samples['B1'] + samples['B2'])
    return dict(mirrors=pairs, control_mean=a, candidate_mean=b,
                reduction_pct=100*(1-b/a), passed=all(pairs) and b < (1-threshold)*a)


def prior_operator(prior):
    for name,digest in PRIOR_SHA.items():
        if sha(prior/name) != digest:
            raise ValueError('Prior evidence hash mismatch: '+name)
    identity = json.loads((prior/'identity.json').read_text())
    data = json.loads((prior/'screen.json').read_text())
    if identity['head'] != '0665022e7b9b88686b9ba2c583d2c463ae7a426a' or identity['tracked_status']:
        raise ValueError('Unexpected prior execution identity')
    if data['policy'] != POLICY or data['status'] != 'running':
        raise ValueError('Unexpected prior policy or prior screen state')
    if (prior/'exit-code.txt').read_text().strip() != '1' or 'Unexpected compilation during candidate generation' not in (prior/'run.log').read_text():
        raise ValueError('Prior evidence is not the expected compilation stop')
    if set(data['operator']) != {'load1','load4'}:
        raise ValueError('Prior operator screen is incomplete')
    for name,item in data['operator'].items():
        samples=item['samples_ms']
        if not item['finite'] or not item['allclose'] or set(samples)!=set(POLICY['operator_order']):
            raise ValueError(name+': invalid prior operator data')
        if any(len(s)!=20 or any(not math.isfinite(x) or x<=0 for x in s) for s in samples.values()):
            raise ValueError(name+': incomplete prior operator samples')
        if paired(samples,.02)!=item['comparison'] or not item['comparison']['passed']:
            raise ValueError(name+': prior operator gate did not pass')
    for name,digest in identity['sources_sha256'].items():
        if name != 'load14_k16_cost/joined_screen.py' and sha(ROOT/name) != digest:
            raise ValueError('Computational source changed since prior screen: '+name)
    return data['operator']


def candidate_wrappers(directory):
    found={}
    for shape in ('(1, 17, 1536)', '(4, 17, 1536)'):
        rows=[]
        for path in directory.rglob('*.py'):
            content=path.read_text(errors='replace')
            if 'assert_size_stride' in content and 'triton_tem_fused_mm_0' in content and shape in content:
                rows.append((str(path.relative_to(directory)),sha(path)))
        if len(rows) != 1:
            raise ValueError('Expected one cached width-17 wrapper for '+shape)
        found[shape]=rows[0]
    return found


def check(run):
    data = json.loads((run / 'screen.json').read_text())
    if data.get('operator_evidence', '').startswith('prior run'):
        old_runtime=json.loads((run/'prior/runtime.json').read_text())
        current_runtime=json.loads((run/'runtime.json').read_text())
        pin=json.loads((run/'extension-pin.json').read_text())
        local_copy=run/'pinned_native'/Path(pin['path']).name
        if pin['sha256'] != old_runtime['native_sha256'] or current_runtime['native_sha256'] != pin['sha256'] or current_runtime['native_path'] != pin['path'] or sha(local_copy) != pin['sha256']:
            raise ValueError('Loaded native binary does not match prior evidence')
        if data['operator'] != prior_operator(run/'prior'):
            raise ValueError('Reused operator data differs from prior evidence')
        if set(data['resumed_numerics']) != {'load1','load4'} or any(not x['finite'] or not x['allclose'] for x in data['resumed_numerics'].values()):
            raise ValueError('Resumed numerical check missing')
        if data['cache_reuse']['before'] != data['cache_reuse']['after']:
            raise ValueError('Candidate-style binaries changed during preparation')
        if data['cache_reuse']['wrappers_before'] != data['cache_reuse']['wrappers_after']:
            raise ValueError('Candidate wrapper cache changed during preparation')
        if {key:row[1] for key,row in data['cache_reuse']['wrappers_before'].items()} != PRIOR_WRAPPER_SHA:
            raise ValueError('Prior generated wrappers differ')
        old=json.loads((run/'prior/compiled-artifacts.json').read_text())
        prior_binaries={name:digest for name,digest in old.items() if name.startswith('triton/') and name.endswith('/triton_.hsaco')}
        if len(prior_binaries) < 2:
            raise ValueError('Prior candidate-style binary evidence missing')
        for name,digest in prior_binaries.items():
            if data['cache_reuse']['before'].get(name) != digest:
                raise ValueError('Prior compiled binary missing or changed')
    if data['status'] != 'completed' or data['decision'] not in ('STOP_OPERATOR_GATE', 'STOP_GENERATION_GATE', 'POSITIVE_SCREEN'):
        raise ValueError('Incomplete screen')
    if set(data['operator']) != {'load1', 'load4'}:
        raise ValueError('Missing operator shapes')
    for item in data['operator'].values():
        if not item['finite'] or not item['allclose'] or paired(item['samples_ms'], .02) != item['comparison']:
            raise ValueError('Invalid numerical or operator comparison record')
        if set(item['samples_ms']) != set(POLICY['operator_order']) or any(len(s) != 20 or any(not math.isfinite(x) or x <= 0 for x in s) for s in item['samples_ms'].values()):
            raise ValueError('Incomplete operator samples')
    if data['decision'] == 'STOP_OPERATOR_GATE':
        if all(item['comparison']['passed'] for item in data['operator'].values()) or data['generation']:
            raise ValueError('Invalid operator stop')
    else:
        if not all(item['comparison']['passed'] for item in data['operator'].values()):
            raise ValueError('Generation ran without operator gate')
        cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
        if len(data['token_gate']) != 4 or any(not r['exact'] or r['outputs'] != c['reference_outputs'] for r,c in zip(data['token_gate'],cases)):
            raise ValueError('Incomplete candidate four-load Token gate')
        if len(data['lifecycle']) != 5 or any(not r['exact'] or r['outputs'] != cases[i]['reference_outputs'] for r,i in zip(data['lifecycle'],(0,3,1,2,0))):
            raise ValueError('Incomplete lifecycle gate')
        if set(data['generation']) != {'load1', 'load4'}:
            raise ValueError('Missing target generation data')
        for name,item in data['generation'].items():
            if set(item['samples_s']) != set(POLICY['generation_order']) or any(len(x)!=5 or any(not math.isfinite(v) or v<=0 for v in x) for x in item['samples_s'].values()):
                raise ValueError('Incomplete generation samples')
            case = cases[0 if name == 'load1' else 3]
            for stage in POLICY['generation_order']:
                rows = item['samples'][stage]
                if [r['time_s'] for r in rows] != item['samples_s'][stage] or any(not r['exact'] or r['outputs'] != case['reference_outputs'] or r['route'] != 'multi-k16' for r in rows):
                    raise ValueError('Invalid measured outputs or routes')
                if stage.startswith('B') and any(not r['candidate_calls'] for r in rows):
                    raise ValueError('Missing measured candidate calls')
            if paired(item['samples_s'], 0) != item['comparison']:
                raise ValueError('Invalid generation comparison')
        if data['compile_observations'] != data['compile_counts_after_prepare']:
            raise ValueError('Compilation observed during screen')
        positive = all(x['comparison']['passed'] for x in data['generation'].values())
        if (data['decision'] == 'POSITIVE_SCREEN') != positive:
            raise ValueError('Inconsistent generation decision')
    return dict(offline_check='PASS', decision=data['decision'], policy=POLICY,
                scope='Bounded development screen, not formal ABBA or official score')


def worker(run):
    os.environ.update(CAP288_EFFECTIVE_RUN=str(run), PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0',
                      PROGEN_QK_JOINT_ROPE='1', PROGEN_QKV_GROUPED='1', TRITON_CACHE_DIR=str(run/'triton'),
                      TORCHINDUCTOR_CACHE_DIR=str(run/'inductor'))
    from cap288_effective_length.runtime import install_run_cache
    install_run_cache()
    import public_test as contest
    contest.configure_runtime()
    import torch
    import cross_module_gemm.core as core
    from mlp_native_environment import environment, require_runtime
    from mlp_native import runtime as native_runtime
    from tools.multi_token_full import check_metrics
    from full_step_graph_common import check_progress
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    before = environment(torch)
    require_runtime(torch, before)
    if not str(before['arch']).startswith('gfx936'):
        raise RuntimeError('Expected real gfx936')
    write(run/'environment-before.json', before)
    resumed = (run/'prior').is_dir()
    if resumed:
        old_runtime=json.loads((run/'prior/runtime.json').read_text())
        native_path=run/'pinned_native'/Path(old_runtime['native_path']).name
        expected=old_runtime['native_sha256']
        if native_path.is_symlink() or sha(native_path) != expected:
            raise ValueError('Pinned native binary differs from prior evidence')
        spec=importlib.util.spec_from_file_location(native_path.stem, native_path)
        native=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)
        if sha(Path(native.__file__).resolve()) != expected:
            raise ValueError('Actually loaded native binary differs from prior evidence')
        native_runtime.load_native=lambda native=native: native
        sys.modules[native_path.stem]=native
        write(run/'extension-pin.json',dict(path=str(Path(native.__file__).resolve()),sha256=expected,
              loader='direct verified copy of prior artifact; no JIT'))
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    solution = contest.load_solution(ROOT/'submission', ROOT/'progen2/checkpoints/progen2-medium',
                                     ROOT/'progen2/tokenizer.json', 'cuda:0')
    if any(p.dtype != torch.float32 for p in solution.model.parameters()):
        raise ValueError('Expected FP32 parameters')
    native = Path(native_runtime.load_native().__file__).resolve()
    write(run/'runtime.json', dict(native_path=str(native), native_sha256=sha(native), metadata=solution.metadata))
    old_operator = prior_operator(run/'prior') if resumed else None
    data = dict(status='running', decision='INCONCLUSIVE', policy=POLICY, operator={}, token_gate=[], lifecycle=[], generation={},
                operator_evidence='prior run 20261104T094209Z-exp-load14-k16-cost-1gzwsj_p' if resumed else 'current run')
    write(run/'screen.json', data)
    original_project = core.project
    originals = {name:getattr(solution,name) for name in ('_verify','_verify_rows')}
    context = {'inside':False, 'variant':'A', 'capture':None, 'calls':0}

    def project(x, weight, bias, width):
        if context['inside'] and tuple(x.shape[:2]) in ((1,17),(4,17)):
            if context['capture'] is not None and not context['capture']:
                context['capture'].extend((x.detach().clone(), weight, bias, width))
            if context['variant'] == 'B':
                context['calls'] += 1
                joined = solution._compiled_linear(x, weight)
                return joined[..., :3*width], joined[..., 3*width:] + bias
        return original_project(x, weight, bias, width)

    def wrap(fn):
        def call(*args, **kwargs):
            context['inside'] = True
            try:
                return fn(*args, **kwargs)
            finally:
                context['inside'] = False
        return call

    core.project = project
    for name, fn in originals.items():
        setattr(solution, name, wrap(fn))

    def generate(case, variant, capture=None, reset=True):
        context.update(variant=variant, capture=capture, calls=0)
        if reset:
            solution.reset()
        torch.cuda.synchronize()
        start = time.perf_counter()
        outputs = solution.generate(case['prefixes'],case['new_tokens'])
        torch.cuda.synchronize()
        elapsed = time.perf_counter()-start
        outputs = contest.validate_outputs(outputs,case['batch_size'],case['new_tokens'])
        diagnostic = solution.route_diagnostics()
        if diagnostic['route'] == 'multi-k16':
            check_metrics(diagnostic['metrics'],case['batch_size'],case['prefix_tokens'],case['new_tokens'],16)
        else:
            check_progress(diagnostic['graph'],'C',case['batch_size'],case['prefix_tokens'],case['new_tokens'])
        exact = outputs == case['reference_outputs']
        if not exact:
            raise ValueError('NUMERICAL_FAILURE: full public output mismatch')
        return dict(time_s=elapsed, exact=exact, outputs=outputs, route=diagnostic['route'],
                    candidate_calls=context['calls'], diagnostics=diagnostic)

    try:
        captured = {}
        for name, index in (('load1',0), ('load4',3)):
            box=[]
            record=generate(cases[index], 'A', box)
            if record['route']!='multi-k16' or not box:
                raise ValueError(name + ': expected actual width 17 verifier input')
            captured[name]=box
        if resumed:
            # Warm the two untouched single-token routes before freezing the
            # compile counters. First captures may compile lazily on DCU.
            data['control_prewarm'] = []
            for index in (1,2):
                record=generate(cases[index], 'A')
                if record['route'] != 'single-graph': raise ValueError('Unexpected prewarm route')
                data['control_prewarm'].append(record)
                write(run/'screen.json',data)
            old_runtime=json.loads((run/'prior/runtime.json').read_text())
            if sha(native) != old_runtime['native_sha256']:
                raise ValueError('Native binary differs from prior screen; cannot reuse its operator gate')
            old_environment=json.loads((run/'prior/environment-after.json').read_text())
            current_environment=environment(torch)
            for key in ('torch','hip','arch','precision','tunable','loaded_libraries'):
                if current_environment[key] != old_environment[key]:
                    raise ValueError('Environment differs from prior screen: '+key)
            write(run/'screen.json',data)
        import torch._inductor.compile_fx as compile_fx
        import triton.compiler.compiler as triton_compiler
        counts={'inductor':0,'triton':0}
        for module,name,key in ((compile_fx,'compile_fx','inductor'),(triton_compiler,'compile','triton')):
            fn=getattr(module,name)
            def observe(original, label):
                def call(*args, **kwargs):
                    counts[label]+=1
                    return original(*args,**kwargs)
                return call
            setattr(module,name,observe(fn,key))
        with torch.inference_mode():
            # If prior measurements are reused, the already validated Triton
            # cache was copied before startup. Check that shape preparation
            # neither changes nor creates a candidate-style binary.
            def candidate_binaries():
                return {str(p.relative_to(run)):sha(p) for p in (run/'triton').rglob('triton_.hsaco') if p.is_file()}
            binary_before = candidate_binaries() if resumed else None
            if resumed:
                wrapper_before=candidate_wrappers(run/'inductor')
                if {key:row[1] for key,row in wrapper_before.items()} != PRIOR_WRAPPER_SHA:
                    raise ValueError('Prior generated wrappers differ')
                old_artifacts=json.loads((run/'prior/compiled-artifacts.json').read_text())
                prior_binaries={name:digest for name,digest in old_artifacts.items() if name.startswith('triton/') and name.endswith('/triton_.hsaco')}
                if len(prior_binaries) < 2: raise ValueError('Prior candidate-style binary evidence missing')
                for name,digest in prior_binaries.items():
                    if binary_before.get(name) != digest:
                        raise ValueError('Prior compiled binary missing or changed: '+name)
            for x,weight,bias,width in captured.values():
                solution._compiled_linear(x,weight)
            torch.cuda.synchronize()
            if resumed:
                binary_after=candidate_binaries()
                wrapper_after=candidate_wrappers(run/'inductor')
                data['cache_reuse']=dict(before=binary_before,after=binary_after,
                                         wrappers_before=wrapper_before,wrappers_after=wrapper_after)
                write(run/'screen.json',data)
                if binary_after != binary_before or wrapper_after != wrapper_before:
                    raise ValueError('Candidate cache changed; prior operator evidence cannot be reused')
            baseline_counts=dict(counts)
            data['compile_counts_after_prepare']=baseline_counts
            write(run/'screen.json',data)
            for name, (x,weight,bias,width) in captured.items():
                a=original_project(x,weight,bias,width)
                joined=solution._compiled_linear(x,weight)
                b=(joined[..., :3*width], joined[..., 3*width:] + bias)
                finite=all(bool(torch.isfinite(t).all()) for t in b)
                close=all(bool(torch.allclose(p,q,rtol=1e-5,atol=1e-5)) for p,q in zip(a,b))
                max_abs=max(float((p-q).abs().max()) for p,q in zip(a,b))
                item=dict(shape=list(x.shape), finite=finite, allclose=close, max_abs=max_abs, samples_ms={})
                if resumed:
                    if not finite or not close: raise ValueError(name+': resumed operator numerical gate failed')
                    data['operator'][name]=old_operator[name]
                    data.setdefault('resumed_numerics',{})[name]=item
                    write(run/'screen.json',data)
                    continue
                data['operator'][name]=item
                write(run/'screen.json',data)
                if not finite or not close:
                    raise ValueError(name+': operator numerical gate failed')
                def baseline(): return original_project(x,weight,bias,width)
                def candidate():
                    joined=solution._compiled_linear(x,weight)
                    return joined[..., :3*width], joined[..., 3*width:] + bias
                for fn in (baseline,candidate):
                    for _ in range(5): fn()
                torch.cuda.synchronize()
                if counts != baseline_counts: raise ValueError('Unexpected compilation during operator warmup')
                for stage in POLICY['operator_order']:
                    fn=baseline if stage.startswith('A') else candidate
                    samples=[]
                    for _ in range(POLICY['operator_repetitions']):
                        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                        start.record(); fn(); end.record(); torch.cuda.synchronize()
                        samples.append(start.elapsed_time(end))
                    if counts != baseline_counts: raise ValueError('Unexpected compilation during operator timing')
                    item['samples_ms'][stage]=samples
                    write(run/'screen.json',data)
                item['comparison']=paired(item['samples_ms'],.02)
                write(run/'screen.json',data)
                print('OPERATOR',name,json.dumps(item['comparison']),flush=True)
        if not all(item['comparison']['passed'] for item in data['operator'].values()):
            data.update(status='completed', decision='STOP_OPERATOR_GATE')
            write(run/'screen.json',data)
            return
        for case in cases:
            row=generate(case,'B')
            if counts != baseline_counts: raise ValueError('Unexpected compilation during candidate generation')
            if (case['batch_size'],case['new_tokens']) in ((1,256),(4,64)) and row['candidate_calls'] == 0:
                raise ValueError('Candidate verification dispatch not observed')
            data['token_gate'].append(row)
            write(run/'screen.json',data)
        for index in (0,3,1,2,0):
            row=generate(cases[index],'B',reset=False)
            if counts != baseline_counts: raise ValueError('Unexpected compilation during lifecycle')
            data['lifecycle'].append(row)
            write(run/'screen.json',data)
        for stage in POLICY['generation_order']:
            variant=stage[0]
            for name,index in (('load1',0),('load4',3)):
                case=cases[index]
                for _ in range(POLICY['warmups']):
                    generate(case,variant)
                    if counts != baseline_counts: raise ValueError('Unexpected compilation during warmup')
                item=data['generation'].setdefault(name,dict(samples_s={}, samples={}))
                samples=[]
                for _ in range(POLICY['samples_per_load']):
                    row=generate(case,variant)
                    if counts != baseline_counts: raise ValueError('Unexpected compilation during timing')
                    if variant=='B' and not row['candidate_calls']: raise ValueError('Missing candidate dispatch')
                    samples.append(row)
                    item['samples'][stage]=samples
                    item['samples_s'][stage]=[r['time_s'] for r in samples]
                    write(run/'screen.json',data)
        for item in data['generation'].values(): item['comparison']=paired(item['samples_s'],0)
        positive=all(item['comparison']['passed'] for item in data['generation'].values())
        data.update(status='completed',decision='POSITIVE_SCREEN' if positive else 'STOP_GENERATION_GATE',
                    compile_observations=counts)
        write(run/'screen.json',data)
    finally:
        core.project=original_project
        for name,fn in originals.items(): setattr(solution,name,fn)
        write(run/'environment-after.json',environment(torch))


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--worker',type=Path)
    p.add_argument('--check',type=Path)
    p.add_argument('--resume-from',type=Path)
    args=p.parse_args()
    if args.check:
        print(json.dumps(check(args.check),indent=2)); return 0
    if args.worker:
        worker(args.worker); return 0
    run=create_run_dir(Path('/public/home/xdzs2026_b0651/results'),ROOT)
    archive=run.with_suffix('.tar'); code=1
    try:
        head=git('rev-parse','HEAD')
        status=git('status','--porcelain')
        tracked=git('status','--porcelain','--untracked-files=no')
        sources=('load14_k16_cost/joined_screen.py','load14_k16_cost/run.py','submission/solution.py',
                 'fc_out_integration/solution.py','load14_multi_token_attention/solution.py',
                 'multi_token_verification/solution.py','multi_token_verification/batched.py',
                 'multi_token_verification/lookup.py','cross_module_gemm/core.py',
                 'joined_gemm_inductor/solution.py','tools/bench_joined_gemm_inductor.py',
                 'public_test.py','public_test_data/public_cases.json')
        write(run/'identity.json',dict(head=head,base=BASE,status=status,tracked_status=tracked,
                                       sources_sha256={p:sha(ROOT/p) for p in sources}))
        write(run/'policy.json',POLICY)
        subprocess.run(['git','-C',str(ROOT),'merge-base','--is-ancestor',BASE,head],check=True)
        if tracked: raise ValueError('Tracked changes; inspect identity.json')
        if args.resume_from:
            prior=args.resume_from.resolve()
            prior_operator(prior)
            saved=run/'prior'; saved.mkdir()
            for name in ('identity.json','screen.json','run.log','exit-code.txt','runtime.json','environment-after.json','compiled-artifacts.json'):
                shutil.copy2(prior/name,saved/name)
            for name in ('triton','inductor'):
                shutil.copytree(prior/name,run/name,symlinks=True)
            native_path=Path(json.loads((prior/'runtime.json').read_text())['native_path'])
            if native_path.is_symlink() or not native_path.resolve().is_relative_to(prior):
                raise ValueError('Prior native path is not an ordinary file in the prior run')
            expected=json.loads((prior/'runtime.json').read_text())['native_sha256']
            if sha(native_path) != expected:
                raise ValueError('Prior native binary changed')
            pinned=run/'pinned_native'; pinned.mkdir()
            shutil.copy2(native_path,pinned/native_path.name)
            if sha(pinned/native_path.name) != expected:
                raise ValueError('Copied native binary differs from prior evidence')
            write(run/'prior-evidence.json',dict(path=str(prior), screen_sha256=sha(prior/'screen.json'),
                  identity_sha256=sha(prior/'identity.json'), note='Prior operator samples reused; full Token gate restarted after route prewarm.'))
        with (run/'run.log').open('w') as log:
            proc=subprocess.run([sys.executable,'-u',str(Path(__file__).resolve()),'--worker',str(run)],
                                cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        code=proc.returncode
        if code:
            print((run/'run.log').read_text()[-12000:],flush=True)
        else:
            report=check(run); write(run/'offline-check.json',report); print(json.dumps(report,indent=2))
    except BaseException:
        (run/'failure.txt').write_text(traceback.format_exc()); traceback.print_exc(); code=1
    finally:
        write(run/'compiled-artifacts.json',{str(p.relative_to(run)):sha(p) for p in run.rglob('*')
              if p.is_file() and not p.is_symlink() and p.suffix in ('.so','.hsaco')})
        (run/'exit-code.txt').write_text(str(code)+'\n'); set_run_permissions(run)
        with tarfile.open(archive,'w',dereference=False) as tar: tar.add(run,arcname=run.name)
        archive.chmod(0o777)
        print('RESULT_DIRECTORY',run,flush=True); print('EVIDENCE_TAR',archive,flush=True)
    return code


if __name__=='__main__': sys.exit(main())
