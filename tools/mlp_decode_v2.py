#!/usr/bin/env python3
"""V2 staged worker: numerical -> complete tokens -> Gate2 -> formal ABBA."""
import argparse
from collections import Counter
import copy
import gc
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback

from mlp_native_common import ROOT, compare, git, paired, sha, sources, write
sys.path.insert(0, str(ROOT))


def reassess(archive):
    with tarfile.open(archive) as tar:
        prefix = 'session-3lOwJuRH/phase1/'
        raw = tar.extractfile(prefix+'comparisons.jsonl').read()
        prior = json.load(tar.extractfile(prefix+'phase1.json'))
        if hashlib.sha256(raw).hexdigest() != prior['comparisons_sha256']:
            raise ValueError('Comparison hash mismatch')
        rows = [json.loads(line) for line in raw.splitlines()]
        if len(rows) != 18720 or len({r['capture'] for r in rows}) != 48:
            raise ValueError('Incomplete Phase 1 evidence')
        if any(not r['passed'] or not r['finite'] or r['rtol'] != 1e-4 or r['atol'] != 1e-5 for r in rows):
            raise ValueError('NUMERICAL_FAILURE: Phase 1 tolerance/finite failure')
        return dict(policy='v2', status='PASS', archive_sha256=sha(archive),
                    comparisons_sha256=prior['comparisons_sha256'], rows=len(rows),
                    bitwise_mismatches=sum(not r['bitwise_equal'] for r in rows),
                    original_status=prior['status'],
                    conclusion='Tolerance passed; repeatability recorded; root cause unknown. No proof of race-free execution.')


def load(contest, name):
    return contest.load_solution(ROOT/name, ROOT/'progen2/checkpoints/progen2-medium',
                                 ROOT/'progen2/tokenizer.json', 'cuda:0')


def local_cases(out, torch, contest, performance=False):
    from mlp_native.runtime import load_native, make_linear
    from mlp_native_decode_only.core import PHASE, ROUTES, install, routing_rows
    from mlp_native_screen import abba
    if performance:
        saved = torch.load(out/'real-calls.pt', map_location='cpu', weights_only=True)
        a = load(contest, 'qkv_fp32_optimized')
    else:
        from mlp_native_capture import capture
        a, calls, weights = capture(out, torch, contest)
        saved = dict(calls=calls, weights=weights)
    # Share fixed model weights/activation without copying the full model.
    native = load_native()
    controls = [block.mlp for block in a.model.transformer.h]
    candidates = []
    for mlp in controls:
        candidate = copy.copy(mlp); candidate._modules = dict(mlp._modules)
        candidates.append(candidate)
    counts = Counter()
    # Install into a lightweight holder using actual blocks copied for isolation.
    holder = copy.copy(a.model); holder._modules = dict(a.model._modules)
    holder.transformer = copy.copy(a.model.transformer)
    holder.transformer._modules = dict(a.model.transformer._modules)
    blocks = []
    for block, mlp in zip(a.model.transformer.h, candidates):
        new = copy.copy(block); new._modules = dict(block._modules); new.mlp = mlp; blocks.append(new)
    holder.transformer.h = torch.nn.ModuleList(blocks)
    counts = install(holder, native)
    rows = []
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    expected = {f'{c["id"]}:{layer}:fc_in:{phase}' for c in cases for layer in (0,13,26) for phase in ('prefill','decode')}
    inputs = {k:v for k,v in saved['calls'].items() if v['meta']['role']=='fc_in'}
    if set(inputs) != expected:
        raise ValueError('24-case coverage differs')
    for key, sample in sorted(inputs.items()):
        meta = sample['meta']; layer = meta['layer']; phase = meta['phase']
        aa, bb = controls[layer], candidates[layer]; x = sample['input'].to('cuda:0')
        token = PHASE.set(phase)
        try:
            ha = aa.fc_in(x); hb = bb.fc_in(x)
            ga = aa.act(ha); gb = bb.act(hb)
            ya = aa.fc_out(ga); yb = bb.fc_out(gb)
            torch.cuda.synchronize()
            numerical = {name:compare(torch, ref, val) for name,ref,val in
                         [('fc_in',ha,hb),('activation',ga,gb),('fc_out',aa.fc_out(ga),bb.fc_out(ga)),
                          ('propagated_fc_out',ya,yb),('MLP',aa(x),bb(x))]}
            repeats = {name:compare(torch, fn(), fn()) for name,fn in
                       [('aten_fc_out',lambda:aa.fc_out(ga)),('candidate_fc_out',lambda:bb.fc_out(gb)),
                        ('aten_MLP',lambda:aa(x)),('candidate_MLP',lambda:bb(x))]}
            good = all(v['passed'] for v in list(numerical.values())+list(repeats.values()))
            row = dict(capture=key, phase=phase, M=meta['M'], layer=layer,
                       numerical=numerical, repeats=repeats, passed=good)
            if performance and good:
                row['raw'] = abba(torch, lambda:aa(x), lambda:bb(x), 8, 16)
                row['statistics'] = paired(row['raw'])
                s = row['statistics']
                row['passed'] &= s['stable_positive'] if phase=='decode' else s['B']['mean'] <= s['A']['mean']*1.01
            rows.append(row)
            write(out/('gate2-cases.json' if performance else 'numerical-cases.json'), rows)
            if not good:
                torch.save(dict(input=x.cpu(), aten=ya.cpu(), candidate=yb.cpu(), meta=meta),
                           out/'numerical-failure.pt')
                raise ValueError('NUMERICAL_FAILURE')
        finally:
            PHASE.reset(token)
    routes = routing_rows(counts)
    for r in routes:
        expected_path = 'native' if r['phase']=='decode' and r['M'] in (1,4,8) else 'aten'
        if r['path'] != expected_path:
            raise ValueError('Routing mismatch')
    write(out/('gate2-routes.json' if performance else 'numerical-routes.json'), routes)
    if len(rows)!=24 or not all(r['passed'] for r in rows):
        raise ValueError('MLP_GATE_FAILURE' if performance else 'NUMERICAL_FAILURE')


def tokens(out, torch, contest):
    from mlp_native_decode_only.core import routing_rows
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    outputs = {}
    for name in ('baseline', 'qkv_fp32_optimized', 'mlp_native_decode_only'):
        torch.manual_seed(0)
        solution = load(contest, name)
        records = []
        for case in cases:
            solution.reset()
            # Diagnostics only, outside performance measurement. Preserve all logits
            # so the first mismatch can be investigated without reproducing a run.
            logits = []
            def hook(module, args, result):
                logits.append(result.logits[:, -1, :].detach().cpu().clone())
            handle = solution.model.register_forward_hook(hook)
            try:
                value = solution.generate(case['prefixes'], case['new_tokens'])
                torch.cuda.synchronize()
            finally:
                handle.remove()
            contest.validate_outputs(value, case['batch_size'], case['new_tokens'])
            torch.save(logits, out/f'{name}-{case["id"]}-logits.pt')
            ids = [[solution.tokenizer.token_to_id(c) for c in seq] for seq in value]
            record = dict(load=case['id'], outputs=value, token_ids=ids, reference_exact=value==case['reference_outputs'])
            if name != 'baseline':
                ref = outputs['baseline'][len(records)]['outputs']
                record['baseline_exact'] = value==ref
                record['first_difference'] = next((dict(sample=i,position=j,actual=a,expected=b)
                    for i,(actual,expected) in enumerate(zip(value,ref))
                    for j,(a,b) in enumerate(zip(actual,expected)) if a!=b), None)
            if name == 'mlp_native_decode_only':
                record['control_exact'] = value==outputs['qkv_fp32_optimized'][len(records)]['outputs']
                record['routing'] = routing_rows(solution.native_routes)
                expected_native = 27*2*(case['new_tokens']-1)
                routes = record['routing']
                # Clear counts per workload, validate every actual route and total.
                if any(r['path'] != ('native' if r['phase']=='decode' and r['M'] in (1,4,8) else 'aten') for r in routes):
                    raise ValueError('Candidate routing mismatch')
                if sum(r['calls'] for r in routes if r['path']=='native') != expected_native:
                    raise ValueError('Candidate native count mismatch')
                if sum(r['calls'] for r in routes if r['phase']=='prefill') != 54:
                    raise ValueError('Candidate prefill count mismatch')
                solution.native_routes.clear()
            records.append(record); outputs[name] = records; write(out/'tokens.json', outputs)
            if not record['reference_exact'] or record.get('baseline_exact') is False or record.get('control_exact') is False:
                raise ValueError('TOKEN_MISMATCH')
        del solution, logits
        gc.collect(); torch.cuda.empty_cache()


def benchmark(out):
    from mlp_native_common import paired
    all_rows = {}
    for block in range(8):
        for leg, variant in enumerate(('A','B','B','A')):
            dest = out/f'benchmark-{block}-{leg}-{variant}'
            env = dict(os.environ, PROGEN_MLP_NATIVE_ROUTE_FILE=str(out/f'benchmark-{block}-{leg}-routes.json'))
            command = [sys.executable,str(ROOT/'tools/benchmark_inference.py'), '--submission',
                       'qkv_fp32_optimized' if variant=='A' else 'mlp_native_decode_only',
                       '--warmup','3','--repeat','5','--output-root',str(dest)]
            with (out/f'benchmark-{block}-{leg}.log').open('w') as log:
                subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            files = list(dest.glob('*/result.json'))
            if len(files)!=1: raise ValueError('Ambiguous benchmark output')
            result = json.loads(files[0].read_text())
            if result['status']!='completed': raise ValueError('Incomplete benchmark')
            for load in result['loads']:
                if not all(r['exact_match'] for r in load['runs']): raise ValueError('TOKEN_MISMATCH')
                import statistics
                all_rows.setdefault(load['load_id'], []).append(dict(block=block,variant=variant,
                    wall_us=statistics.mean(r['time_s'] for r in load['runs'])*1e6))
            write(out/'benchmark-pairs.json', all_rows)
    stats = {k:paired(v) for k,v in all_rows.items()}
    import math
    speedup = math.exp(sum(math.log(s['A']['mean']/s['B']['mean']) for s in stats.values())/4)
    write(out/'benchmark-summary.json', dict(loads=stats, geometric_speedup=speedup))
    if len(stats)!=4 or not all(s['stable_positive'] for s in stats.values()) or speedup<=1:
        raise ValueError('PERFORMANCE_FAILURE')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--stage',choices=['numerical','tokens','gate2','benchmark'],required=True)
    p.add_argument('--phase1-archive',type=Path)
    args = p.parse_args(); out = args.out.resolve(); out.mkdir(parents=True,exist_ok=True)
    if (out/(args.stage+'-status.json')).exists():
        raise ValueError('Stage already attempted; preserve evidence and use a new run directory')
    os.environ['PROGEN_MLP_NATIVE_DECODE_ONLY']='1'
    for k in ('PYTORCH_TUNABLEOP_ENABLED','PYTORCH_TUNABLEOP_TUNING'):
        if os.environ.get(k,'0')!='0': raise ValueError(k+' must be 0')
        os.environ[k]='0'
    identity = dict(commit=git('rev-parse','HEAD'), sources=sources())
    for folder in ('mlp_native_decode_only','tools'):
        for file in (ROOT/folder).glob('*.py'):
            if folder=='mlp_native_decode_only' or file.name=='mlp_decode_v2.py':
                identity['sources'][str(file.relative_to(ROOT))]=sha(file)
    prerequisites = {'numerical':None,'tokens':'numerical','gate2':'tokens','benchmark':'gate2'}
    prior = prerequisites[args.stage]
    if prior:
        gate = json.loads((out/(prior+'-status.json')).read_text())
        if gate['status']!='PASS' or gate['identity']!=identity: raise ValueError('Prerequisite absent/failed/source changed')
    status = dict(status='BLOCKED',stage=args.stage,identity=identity, policy='v2')
    try:
        if args.stage=='numerical':
            if not args.phase1_archive: raise ValueError('--phase1-archive required')
            write(out/'phase1-v2-review.json',reassess(args.phase1_archive))
        import public_test as contest
        contest.configure_runtime()
        import torch
        from mlp_native_environment import environment,require_runtime
        env = environment(torch); write(out/(args.stage+'-environment.json'),env);require_runtime(torch,env)
        if args.stage=='benchmark': benchmark(out)
        else:
            with torch.inference_mode():
                if args.stage=='tokens': tokens(out,torch,contest)
                else: local_cases(out,torch,contest,performance=args.stage=='gate2')
        status['status']='PASS'
    except Exception as exc:
        status.update(error=str(exc),traceback=traceback.format_exc())
        status['status']='FAIL' if str(exc) in ('NUMERICAL_FAILURE','TOKEN_MISMATCH','MLP_GATE_FAILURE','PERFORMANCE_FAILURE') else 'BLOCKED'
    write(out/(args.stage+'-status.json'),status)
    states = {}
    for stage in ('numerical','tokens','gate2','benchmark'):
        path = out/(stage+'-status.json')
        states[stage] = json.loads(path.read_text())['status'] if path.exists() else 'NOT_RUN'
    final = 'PERFORMANCE_CANDIDATE' if states['benchmark']=='PASS' else status.get('error','UNASSIGNED')
    if final not in ('PERFORMANCE_CANDIDATE','NUMERICAL_FAILURE','TOKEN_MISMATCH','MLP_GATE_FAILURE','PERFORMANCE_FAILURE'):
        final = 'UNASSIGNED (BLOCKED or remaining stages NOT_RUN)'
    (out/'REPORT.md').write_text('# Decode-only v2 execution\n\n'
        +'Policy: v2. Original v1 BLOCKED evidence remains unchanged.\n\n'
        +'| Stage | State |\n|---|---|\n'
        +''.join(f'| {k} | {v} |\n' for k,v in states.items())
        +f'\nLatest reason: {status.get("error","completed requested stage")}\n\nConclusion: {final}\n'
        +'\nUnexecuted stages require the preceding PASS; no performance inference from operator tests.\n')
    print(json.dumps({k:v for k,v in status.items() if k!='identity'},indent=2))
    return 0 if status['status']=='PASS' else 2


if __name__=='__main__': sys.exit(main())
