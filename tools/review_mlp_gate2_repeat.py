#!/usr/bin/env python3
"""Read-only review of the preregistered R0/R1 archives; never executes a model."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile
import tempfile

from mlp_native_common import ROOT, sha, write
from review_mlp_dispatch_gate2 import review
from review_mlp_gate2_stability import diagnose, FAILURE

SESSIONS = [('R0','20261101-181601','6c3c424360feed8da47dc46bd6710ef148fcfa6cd59ef290cbbb1591476dc84b'),
            ('R1','stability-repeat01','9eddca3cd9355e438695fffa486c6a9f0f01d31857d16c9da174c91dd54695b0')]
HELPERS = ('tools/review_mlp_dispatch_gate2.py','tools/mlp_dispatch_gate2_common.py',
           'tools/mlp_native_common.py','tools/run_mlp_block_dispatch.py',
           'tools/review_mlp_block_dispatch.py','tools/review_mlp_dispatch_tokens.py',
           'tools/mlp_dispatch_tokens_common.py','tools/mlp_native_screen.py')


def read(root, name):
    return json.loads((root/name).read_text())


def extract(archive, destination, expected):
    if sha(archive)!=expected:
        raise ValueError('Archive identity mismatch: '+str(archive))
    with tarfile.open(archive) as tf:
        for m in tf.getmembers():
            n=Path(m.name)
            if n.is_absolute() or '..' in n.parts or not(m.isdir() or m.isfile()):
                raise ValueError('Unsafe archive entry: '+m.name)
        tf.extractall(destination)


def audit(root):
    identity=read(root,'identity.json')
    for name in HELPERS:
        if sha(ROOT/name)!=identity['sources'][name]:
            raise ValueError('Original helper changed: '+name)
    result=review(root)
    for name,digest in identity['sources'].items():
        blob=subprocess.check_output(['git','-C',str(ROOT),'show',identity['head']+':'+name])
        if hashlib.sha256(blob).hexdigest()!=digest:
            raise ValueError('Runtime source differs from recorded Git HEAD: '+name)
    expected_order=[(r['case'],r['scope']) for r in read(root,'gate2-cases.json')]
    raw=[json.loads(line) for line in (root/'raw.jsonl').read_text().splitlines()]
    if [(r['case'],r['scope']) for r in raw[::32]]!=expected_order:
        raise ValueError('Scope execution order differs')
    sidecar=root.parent/(root.name+'.offline-review.json')
    if read(sidecar.parent,sidecar.name)!=result:
        raise ValueError('Server/local independent review differs')
    result.update(runtime_head=identity['head'],branch=identity['branch'],
                  runtime_worktree=identity['worktree'],git_source_blobs_verified=len(identity['sources']),
                  evidence_files_verified=len(read(root,'evidence-sha256.json')),
                  identity_before_after_equal=identity==read(root,'identity-after.json'),
                  environment_before_after_equal=read(root,'environment-before.json')==read(root,'environment-after.json'))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--original',type=Path,required=True)
    p.add_argument('--repeat',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();out=args.out.resolve()
    if out.exists(): raise FileExistsError(out)
    archives=[args.original.resolve(),args.repeat.resolve()]
    with tempfile.TemporaryDirectory(prefix='mlp-gate2-repeat-review-') as d:
        roots=[];audits=[]
        for (label,session,digest),archive in zip(SESSIONS,archives):
            target=Path(d)/label;extract(archive,target,digest)
            root=target/'results/mlp-dispatch-gate2'/session
            roots.append(root);audits.append(audit(root))
        if audits[0]['verdict']!='GATE2_FAILURE' or audits[1]['verdict']!='GATE2_PASS':
            raise ValueError('Unexpected verdict for this frozen evidence pair')
        if audits[1]['runtime_head']!='c4673e1ccfad4eb8ea06f3c0bcd1042ae9a7940b':
            raise ValueError('Repeat did not use frozen preregistration HEAD')
        names=('environment-before.json','environment-after.json','native-runtime.json',
               'model-runtime.json','config.json','implementation.json','installation.json',
               'routes.json','capture.json','capture-outputs.json','token-prerequisite-review.json')
        same={name:read(roots[0],name)==read(roots[1],name) for name in names}
        if not all(same.values()): raise ValueError('Cross-session identity/config differs: '+repr(same))
        r0,r1=[{(r['case'],r['scope']):r for r in read(root,'gate2-cases.json')} for root in roots]
        comparisons=[]
        for key,a in r0.items():
            b=r1[key];row=dict(case=key[0],scope=key[1],phase=a['phase'],layer=a['layer'],M=a['M'])
            for label,r in (('R0',a),('R1',b)):
                c=r['comparison']
                row[label]=dict(passed=r['passed'],A_us=c['A']['mean'],C_us=c['B']['mean'],
                                reduction_percent=c['reduction_percent'],stable_positive=c['stable_positive'],
                                ci95_saving_us=c['ci95_saving_us'],A_cv=c['A']['cv'],C_cv=c['B']['cv'])
            comparisons.append(row)
        diagnostics={}
        for label,root in zip(('R0','R1'),roots):
            groups=defaultdict(list)
            for line in (root/'raw.jsonl').read_text().splitlines():
                r=json.loads(line);r['wall_minus_enqueue_us']=r['wall_us']-r['host_enqueue_us']
                groups[r['case'],r['scope']].append(r)
            diagnostics[label]=diagnose(groups[FAILURE,'mlp_bound'])
        result=dict(ORIGINAL_GATE2='GATE2_FAILURE',REPEAT_GATE2='GATE2_PASS',
                    sessions=audits,cross_session_equal=same,scope_comparisons=comparisons,
                    prior_failure_diagnostics=diagnostics,
                    historical_conclusion='REPEAT_JUSTIFIED',
                    independent_decision='ACCEPT_R1_AS_NEW_GATE2_EVIDENCE',
                    recommendation='May prepare a separately frozen full-model ABBA; do not auto-run',
                    cross_session_stable_gate2_pass=False,full_model_speedup='NOT_MEASURED',
                    abba='NOT_RUN',benchmark='NOT_RUN',profiler='NOT_RUN',
                    unresolved=['Original failure cause unproven',
                                'Two sessions disagree in overall Gate2 verdict',
                                'Fixed ABBA position confounding and unobserved hardware state remain',
                                'No full-model performance or integration acceptance'],
                    sources=[dict(session=label,archive=str(archive.relative_to(ROOT)),sha256=digest)
                             for (label,_,digest),archive in zip(SESSIONS,archives)],
                    script='tools/review_mlp_gate2_repeat.py',script_sha256=sha(Path(__file__)))
        out.mkdir(parents=True,exist_ok=False)
        write(out/'audit.json',result)
        with (out/'comparisons.csv').open('x',newline='') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(['case','scope','M','R0_pass','R1_pass','R0_reduction_percent','R1_reduction_percent','R0_A_us','R0_C_us','R1_A_us','R1_C_us'])
            for r in comparisons:
                a,b=r['R0'],r['R1'];w.writerow([r['case'],r['scope'],r['M'],a['passed'],b['passed'],a['reduction_percent'],b['reduction_percent'],a['A_us'],a['C_us'],b['A_us'],b['C_us']])
        # Byte-for-byte small evidence subset; its original manifest still refers to the full archive.
        snapshot=out/'raw';snapshot.mkdir()
        for f in roots[1].iterdir():
            if f.is_file() and f.suffix in ('.json','.jsonl') and f.name!='cases.json':
                (snapshot/f.name).write_bytes(f.read_bytes())
        for suffix in ('.log','.offline-review.json'):
            name=roots[1].name+suffix
            (snapshot/name).write_bytes((roots[1].parent/name).read_bytes())
    for archive,(_,_,digest) in zip(archives,SESSIONS):
        if sha(archive)!=digest: raise ValueError('Original archive changed')
    print(json.dumps(dict(ORIGINAL_GATE2=result['ORIGINAL_GATE2'],REPEAT_GATE2=result['REPEAT_GATE2'],
                          independent_decision=result['independent_decision'],sessions=audits),indent=2))


if __name__=='__main__':main()
