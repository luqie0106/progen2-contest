"""Small, dependency-free evidence/statistics helpers for this one experiment."""
import hashlib
import json
import math
from pathlib import Path
import random
import statistics as S
import subprocess

ROOT = Path(__file__).resolve().parents[1]
BASE = '8a0d526b5f7ce49a30736d05c841aee093e30c01'
MS = (1,4,8,32,128,256,2048)
ROLES = ('fc_in','fc_out')
RTOL, ATOL = 1e-4, 1e-5  # Operator screen only, never model acceptance.


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n')


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''): h.update(block)
    return h.hexdigest()


def git(*args):
    return subprocess.check_output(['git','-C',str(ROOT),*args],text=True).strip()


def sources():
    names=git('ls-files').splitlines()
    # Include newly authored experiment files even before a first commit, for local checks.
    names += [str(p.relative_to(ROOT)) for folder in ('mlp_native','tools')
              for p in (ROOT/folder).glob('*') if p.is_file() and
              (folder=='mlp_native' or p.name.startswith(('mlp_native_','run_mlp_native','review_mlp_native','check_mlp_native')))]
    return {n:sha(ROOT/n) for n in sorted(set(names)) if (ROOT/n).is_file() and not n.startswith(('reports/','docs/'))}


def quantile(values, q):
    a=sorted(values); x=(len(a)-1)*q; i=int(x)
    return a[i]+(a[min(i+1,len(a)-1)]-a[i])*(x-i)


def distribution(a):
    if not a or any(not math.isfinite(x) or x<=0 for x in a):
        raise ValueError('Missing/nonpositive/nonfinite timing')
    median=S.median(a); mad=S.median(abs(x-median) for x in a)
    flags=[i for i,x in enumerate(a) if mad>0 and abs(x-median)>8*1.4826*mad]
    stdev=S.stdev(a) if len(a)>1 else 0
    return dict(n=len(a),mean=S.mean(a),median=median,min=min(a),max=max(a),p50=median,
                p90=quantile(a,.9),stdev=stdev,cv=stdev/S.mean(a),outlier_indices=flags)


def paired(rows):
    blocks=sorted({r['block'] for r in rows}); a=[]; b=[]; savings=[]
    for block in blocks:
        legs=[r for r in rows if r['block']==block]
        if [x['variant'] for x in legs]!=['A','B','B','A']:
            raise ValueError('Incomplete or reordered ABBA block')
        aa=[x['wall_us'] for x in legs if x['variant']=='A']
        bb=[x['wall_us'] for x in legs if x['variant']=='B']
        a+=aa; b+=bb; savings.append(S.mean(aa)-S.mean(bb))
    da,db=distribution(a),distribution(b)
    rng=random.Random(20261101)
    boot=sorted(S.mean(rng.choices(savings,k=len(savings))) for _ in range(3000))
    ci=[quantile(boot,.025),quantile(boot,.975)]
    half=len(savings)//2
    # Flagged outliers cannot manufacture a promotion: both unfiltered and
    # predeclared 8-MAD-filtered means/medians must favor B. Raw rows never deleted.
    fa=[x for i,x in enumerate(a) if i not in da['outlier_indices']]
    fb=[x for i,x in enumerate(b) if i not in db['outlier_indices']]
    stable=(len(blocks)>=8 and da['mean']>db['mean'] and da['median']>db['median']
            and ci[0]>0 and sum(s>0 for s in savings)>=.75*len(savings)
            and S.mean(savings[:half])>0 and S.mean(savings[half:])>0
            and S.mean(fa)>S.mean(fb) and S.median(fa)>S.median(fb))
    return dict(A=da,B=db,saving_us_by_block=savings,ci95_saving_us=ci,
                stable_positive=stable,reduction_percent=(1-db['mean']/da['mean'])*100,
                filtered_A=distribution(fa),filtered_B=distribution(fb))


def compare(torch, reference, output):
    r=reference.detach(); y=output.detach()
    if r.shape!=y.shape or r.dtype!=torch.float32 or y.dtype!=torch.float32:
        return dict(passed=False,reason='shape/dtype mismatch')
    finite=bool(torch.isfinite(r).all() and torch.isfinite(y).all())
    diff=(r-y).abs()
    return dict(passed=finite and bool(torch.allclose(r,y,rtol=RTOL,atol=ATOL)),
                finite=finite,nan_count=int(torch.isnan(y).sum()),inf_count=int(torch.isinf(y).sum()),
                bitwise_equal=bool(torch.equal(r.contiguous().view(torch.int32),y.contiguous().view(torch.int32))),
                max_abs_error=float(diff.max()) if finite else None,
                max_rel_error=float((diff/r.abs().clamp_min(1e-12)).max()) if finite else None,
                relative_denominator_floor=1e-12,rtol=RTOL,atol=ATOL)


def tensor_info(t):
    return dict(shape=list(t.shape),stride=list(t.stride()),dtype=str(t.dtype),
                contiguous=t.is_contiguous(),storage_offset=t.storage_offset(),
                device=str(t.device),layout=str(t.layout))


def validate_plan_evidence(session,gate):
    session=Path(session)
    operators=json.loads((session/'operator-results.json').read_text())
    mlps=json.loads((session/'mlp-results.json').read_text())
    plan=gate['plan']
    if set(plan)!=set(ROLES) or any(set(plan[r])!={str(m) for m in MS} for r in ROLES):
        raise ValueError('Plan does not cover all observed M/roles')
    if not any(v!=-2 for r in ROLES for v in plan[r].values()):
        raise ValueError('No changed native operation in promoted plan')
    for role in ROLES:
        for m in MS:
            index=plan[role][str(m)]
            if index==-2:continue
            candidates=[r for r in operators if (r['role'],r['M'],r['index'])==(role,m,index)]
            if len(candidates)!=1:raise ValueError('Plan candidate absent/ambiguous')
            row=candidates[0]
            if not row['correctness_passed'] or not row['correctness'] or not all(c['passed'] for c in row['correctness']):
                raise ValueError('Plan candidate lacks numerical evidence')
            if not paired(row['confirmation_raw'])['stable_positive']:
                raise ValueError('Plan candidate failed independent confirmation')
    selected=[r for r in mlps if r['plan']==plan and r['passed']]
    if len(selected)!=1 or len(selected[0]['cases'])!=24:
        raise ValueError('Need complete MLP evidence for 3 layers/4 loads/2 phases')
    workloads=json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    expected={f'{c["id"]}:{layer}:fc_in:{phase}':c['batch_size']*(c['prefix_tokens'] if phase=='prefill' else 1)
              for c in workloads for layer in (0,13,26) for phase in ('prefill','decode')}
    keys=[]
    for case in selected[0]['cases']:
        if expected.get(case['capture'])!=case['M']:
            raise ValueError('MLP capture/M differs from real workload coverage')
        keys.append(case['capture'])
        if not case['numerical']['passed']:raise ValueError('MLP numerical failure')
        stats=paired(case['raw'])
        changed=any(plan[r][str(case['M'])]!=-2 for r in ROLES)
        if case['changed']!=changed:raise ValueError('MLP route label differs from plan')
        if changed:
            if not stats['stable_positive']:raise ValueError('MLP net gain absent')
        elif stats['B']['mean']>stats['A']['mean']*1.01:
            raise ValueError('Default route wrapper regresses untouched M')
    if set(keys)!=set(expected):raise ValueError('Incomplete/duplicate MLP context evidence')


def verify_gate(session):
    session=Path(session)
    gate=json.loads((session/'gate2.json').read_text())
    if gate.get('passed') is not True or gate['sources']!=sources():
        raise ValueError('Gate 2 absent/failed or experiment source changed')
    for name,digest in gate['evidence_sha256'].items():
        if sha(session/name)!=digest: raise ValueError('Gate evidence changed: '+name)
    validate_plan_evidence(session,gate)
    return gate
