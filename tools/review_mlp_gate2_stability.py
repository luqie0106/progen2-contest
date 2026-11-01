#!/usr/bin/env python3
"""Read original Gate2 archive; write only new offline diagnostic artifacts.

No Torch import, inference, sample filtering, threshold change or historical rewrite.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import statistics as S
import subprocess
import tarfile
import tempfile

from mlp_native_common import ROOT, sha, write
from mlp_dispatch_gate2_common import evaluate
from review_mlp_dispatch_gate2 import review

ARCHIVE_SHA = '6c3c424360feed8da47dc46bd6710ef148fcfa6cd59ef290cbbb1591476dc84b'
SESSION = 'results/mlp-dispatch-gate2/20261101-181601'
FAILURE = 'load3_b4_l32_g512:13:prefill'


def slope(values):
    center = (len(values)-1)/2
    return sum((i-center)*(v-S.mean(values)) for i, v in enumerate(values))/sum(
        (i-center)**2 for i in range(len(values)))


def lag1(values):
    # Descriptive centered lag-1 autocorrelation, denominator includes all n values.
    mean = S.mean(values)
    denominator = sum((v-mean)**2 for v in values)
    return sum((a-mean)*(b-mean) for a, b in zip(values, values[1:]))/denominator if denominator else None


def diagnose(rows):
    def diff(metric, start, stop):
        r = rows[start:stop]
        a = S.mean(x[metric] for x in r if x['variant']=='A')
        c = S.mean(x[metric] for x in r if x['variant']=='B')
        return dict(A_us=a, C_us=c, C_minus_A_us=c-a, regression_percent=(c/a-1)*100)
    blocks = []
    for i in range(8):
        r = rows[4*i:4*i+4]
        blocks.append(dict(block=i, **diff('wall_us',4*i,4*i+4),
                           A_first_C_minus_A_us=r[1]['wall_us']-r[0]['wall_us'],
                           C_first_C_minus_A_us=r[2]['wall_us']-r[3]['wall_us']))
    deltas = [b['C_minus_A_us'] for b in blocks]
    slots = [S.mean(rows[4*b+s]['wall_us'] for b in range(8)) for s in range(4)]
    a = [r['wall_us'] for r in rows if r['variant']=='A']
    c = [r['wall_us'] for r in rows if r['variant']=='B']
    return dict(label='POST-HOC DIAGNOSTIC', blocks=blocks,
                halves=[diff('wall_us',0,16),diff('wall_us',16,32)],
                host_enqueue=diff('host_enqueue_us',0,32),
                wall_minus_enqueue=diff('wall_minus_enqueue_us',0,32),
                slot_means_us=slots,
                A_first_C_minus_A_us=S.mean(b['A_first_C_minus_A_us'] for b in blocks),
                C_first_C_minus_A_us=S.mean(b['C_first_C_minus_A_us'] for b in blocks),
                delta_lag1=lag1(deltas), delta_stdev_us=S.stdev(deltas),
                delta_slope_us_per_block=slope(deltas),
                A_slope_us_per_side_leg=slope(a), C_slope_us_per_side_leg=slope(c),
                regression_block_count=sum(d>0 for d in deltas))


def analyze(root, archive, out):
    identity = json.loads((root/'identity.json').read_text())
    # Recalculation uses current helper code, so bind it to recorded source bytes.
    for name in ('tools/review_mlp_dispatch_gate2.py','tools/mlp_dispatch_gate2_common.py',
                 'tools/mlp_native_common.py','tools/run_mlp_block_dispatch.py',
                 'tools/review_mlp_block_dispatch.py','tools/review_mlp_dispatch_tokens.py',
                 'tools/mlp_dispatch_tokens_common.py'):
        if sha(ROOT/name)!=identity['sources'][name]:
            raise ValueError('Review helper changed since original run: '+name)
    audit = review(root)  # Reuse frozen 48-scope evaluation and complete evidence review.
    assert audit['verdict']=='GATE2_FAILURE' and audit['timing_legs']==1536
    checked = 0
    for name, digest in identity['sources'].items():
        blob = subprocess.check_output(['git','-C',str(ROOT),'show',identity['head']+':'+name])
        if hashlib.sha256(blob).hexdigest()!=digest:
            raise ValueError('Runtime source does not match Git: '+name)
        checked += 1
    raw = [json.loads(line) for line in (root/'raw.jsonl').read_text().splitlines()]
    groups = defaultdict(list)
    order = []
    for i, r in enumerate(raw):
        key = (r['case'],r['scope'])
        if not order or key!=order[-1]: order.append(key)
        r = dict(r,global_leg=i,wall_minus_enqueue_us=r['wall_us']-r['host_enqueue_us'])
        groups[key].append(r)
    if len(order)!=48 or len(set(order))!=48:
        raise ValueError('Timing scopes interleaved or repeated')
    cases = []
    original = json.loads((root/'gate2-cases.json').read_text())
    for case, scope in order:
        rows = groups[case,scope]
        result = evaluate(case.rsplit(':',1)[1],rows)
        saved = next(r for r in original if (r['case'],r['scope'])==(case,scope))
        cases.append(dict(case=case,scope=scope,layer=saved['layer'],M=saved['M'],
                          phase=saved['phase'],first_global_leg=rows[0]['global_leg'],
                          **result,diagnostic=diagnose(rows)))
    env = json.loads((root/'environment-before.json').read_text())
    failure = next(r for r in cases if r['case']==FAILURE and r['scope']=='mlp_bound')
    s = failure['comparison']
    failure['excess_over_one_percent_us'] = s['B']['mean']-s['A']['mean']*1.01
    failure['C_minus_A_us'] = s['B']['mean']-s['A']['mean']
    token = json.loads((root/'token-prerequisite-review.json').read_text())
    result = dict(conclusion='REPEAT_JUSTIFIED',ORIGINAL_GATE2='GATE2_FAILURE',
                  allow_model_abba=False,archive=str(archive.relative_to(ROOT)) if archive.is_relative_to(ROOT) else str(archive),
                  archive_sha256=sha(archive),session=SESSION,
                  review_checkout_head=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
                  analysis_script='tools/review_mlp_gate2_stability.py',analysis_script_sha256=sha(Path(__file__)),
                  runtime_identity=identity,git_source_blobs_verified=checked,
                  identity_before_after_equal=identity==json.loads((root/'identity-after.json').read_text()),
                  environment=env,environment_before_after_equal=env==json.loads((root/'environment-after.json').read_text()),
                  frozen_implementation=json.loads((root/'implementation.json').read_text()),
                  original_audit=audit,token_prerequisite=token,
                  case_passes=24-len({r['case'] for r in cases if not r['passed']}),
                  scope_passes=sum(r['passed'] for r in cases),failed_scope=failure,cases=cases,
                  confirmed=['Shared normalized input object in prefill mlp_bound closures',
                             'Distinct shallow MLP objects; shared Linear/weight/bias/act/dropout',
                             'Fixed ABBA slots; no independent BAAB blocks',
                             'CPU wall timing with synchronization; not device-only time',
                             'TunableOp enabled=false and tuning=false'],
                  unresolved=['No timestamps between scopes or per-call timings',
                              'No host scheduling, other-process, device clock/temperature or allocator trace',
                              'No runtime pointer/alignment or per-job hook census snapshot',
                              'No independent session repetition; cause and warmup adequacy unproven'],
                  repeat_protocol=dict(new_sessions=1,cases=24,scopes=48,blocks=8,repeats=16,
                                       warmup_per_side=5,legs=1536,bootstrap_draws=3000,seed=20261101,
                                       prefill_max_mean_regression=.01,decode='unchanged stable_positive',
                                       stop='No retry or replacement; errors stop; performance failure still completes all scopes',
                                       report='Keep both sessions separately; discordance is not a stable Gate2 pass'))
    # Create output only after successful full validation; never reuse an output directory.
    out.mkdir(parents=True,exist_ok=False)
    write(out/'GATE2_STABILITY_REVIEW.json',result)
    with (out/'scope-comparison.csv').open('x',newline='') as f:
        w=csv.writer(f,lineterminator="\n");w.writerow(['case','scope','M','passed','A_us','C_us','regression_percent','CI_saving_low_us','CI_saving_high_us'])
        for r in cases:
            s=r['comparison'];w.writerow([r['case'],r['scope'],r['M'],r['passed'],s['A']['mean'],s['B']['mean'],-s['reduction_percent'],*s['ci95_saving_us']])
    with (out/'failed-scope-sequence.csv').open('x',newline='') as f:
        rows=groups[FAILURE,'mlp_bound'];w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator="\n");w.writeheader();w.writerows(rows)
    print(json.dumps(dict(conclusion=result['conclusion'],original=audit,failed_scope=failure),indent=2))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path);p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();archive=args.archive.resolve();out=args.out.resolve()
    if sha(archive)!=ARCHIVE_SHA: raise ValueError('Unexpected original archive SHA256')
    if out.exists(): raise FileExistsError(out)
    with tempfile.TemporaryDirectory(prefix='mlp-gate2-stability-') as d:
        with tarfile.open(archive) as tf:
            for m in tf.getmembers():
                n=Path(m.name)
                if n.is_absolute() or '..' in n.parts or not(m.isdir() or m.isfile()):
                    raise ValueError('Unsafe archive member: '+m.name)
            tf.extractall(d)
        analyze(Path(d)/SESSION,archive,out)
    if sha(archive)!=ARCHIVE_SHA: raise ValueError('Original archive changed')


if __name__=='__main__':main()
