#!/usr/bin/env python3
"""Offline source/manifest/token/bit/timing review of the four returned sessions."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'tools'))
from mlp_native_common import sha,write
from full_step_graph_common import check_progress,lifecycle
from review_graph_ablation import review,times,environment_key
from graph_ablation_common import screen
NAMES=['20261102-124614-screen','20261102-130138-double-add',
       '20261102-131419-screen','20261102-150757-double-add']


def read(p):return json.loads(p.read_text())


def compare(a,b,path=''):
    if isinstance(a,dict):
        if not isinstance(b,dict) or a.keys()!=b.keys():raise ValueError('Report structure differs: '+path)
        return max([0]+[compare(a[k],b[k],path+'/'+k) for k in a])
    if isinstance(a,list):
        if not isinstance(b,list) or len(a)!=len(b):raise ValueError('Report length differs: '+path)
        return max([0]+[compare(x,y,path+'/'+str(i)) for i,(x,y) in enumerate(zip(a,b))])
    if type(a) in (float,int) and type(b) in (float,int):
        if not math.isclose(a,b,rel_tol=1e-12,abs_tol=1e-12):raise ValueError('Report value differs: '+path)
        return abs(a-b)
    if a!=b:raise ValueError('Report value differs: '+path)
    return 0


def source_check(identity):
    commit=identity['head']
    for name,digest in identity['sources'].items():
        data=subprocess.check_output(['git','show',commit+':'+name],cwd=ROOT)
        if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('Captured source differs: '+name)
    return dict(commit=commit,files=len(identity['sources']),all_match=True)


def original_check(original,name):
    archive=original/(name+'.tar.gz')
    prefix='results/graph-ablation/'
    with tarfile.open(archive,'r:gz') as tar:
        actual={}
        for m in tar:
            if not m.isfile():continue
            if not m.name.startswith(prefix) or '..' in Path(m.name).parts:raise ValueError('Unexpected archive member')
            relative=m.name[len(prefix):]
            actual[relative]=hashlib.sha256(tar.extractfile(m).read()).hexdigest()
    expected={str(p.relative_to(original)):sha(p) for p in (original/name).rglob('*') if p.is_file()}
    for suffix in ('.log','.offline-review.json'):
        expected[name+suffix]=sha(original/(name+suffix))
    if actual!=expected:raise ValueError('Archive/extracted files differ: '+name)
    return dict(sha256=sha(archive),files=len(actual),archive_matches_decoded=True)


def inspect(root,original=None):
    audit=dict(sessions={},hardware_run_by_this_review=False,automatic_merge=False)
    if original and (original.parent/'graph-ablation.zip').exists():
        audit['original_zip_sha256']=sha(original.parent/'graph-ablation.zip')
    for name in NAMES:
        out=root/name;identity=read(out/'identity.json')
        if identity!=read(out/'identity-after.json'):raise ValueError('Session source changed')
        actual={str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file() and p!=out/'evidence-sha256.json'}
        if actual!=read(out/'evidence-sha256.json'):raise ValueError('Manifest differs: '+name)
        cases=read(out/'cases.json')['loads']
        if cases!=read(ROOT/'public_test_data/public_cases.json')['loads']:raise ValueError('Public cases differ')
        new=read(out/'config.json')['policy'].get('evidence_version')==2
        a=dict(source=source_check(identity),manifest_files=len(actual),manifest_pass=True,
               evidence_version=2 if new else 1,full_token_positions=0,measured_token_positions=0,
               numerical_raw_files=0,processes=len(read(out/'processes.json')))
        if original:a['input_archive']=original_check(original,name)
        for worker in read(out/'processes.json'):
            p=out/worker['name']
            if worker['exit_code']!=0:raise ValueError('Failed worker: '+worker['name'])
            if read(p/'identity.json')!=identity:raise ValueError('Worker source differs')
            if environment_key(p)!=environment_key(out/'tokens-control'):raise ValueError('Worker environment differs')
            if worker['name'].startswith('tokens-'):
                rows=read(p/'outputs.json')
                if [r['load'] for r in rows]!=[c['id'] for c in cases]:raise ValueError('Incomplete full public token gate')
                for row,c in zip(rows,cases):
                    if row['outputs']!=c['reference_outputs']:raise ValueError('Full public tokens differ')
                    check_progress(row['diagnostics'],'C',c['batch_size'],c['prefix_tokens'],c['new_tokens'])
                    a['full_token_positions']+=c['batch_size']*c['new_tokens']
                extra=read(p/'lifecycle.json')
                if len(extra)!=5:raise ValueError('Incomplete lifecycle')
                for row,q in zip(extra,lifecycle(cases)):
                    check_progress(row['diagnostics'],'C',q['batch'],q['length'],q['tokens'])
                if [r['outputs'] for r in extra]!=[r['outputs'] for r in read(out/'tokens-control/lifecycle.json')]:raise ValueError('Lifecycle differs')
                a['numerical_raw_files']+=len(list((p/'numerical').glob('*.json')))
            else:
                times(p,cases[:2])
                a['measured_token_positions']+=5*sum(c['batch_size']*c['new_tokens'] for c in cases[:2])
        if new:
            report=review(out)
            a['numerical_review']='PASS: independently recomputed saved output bits and compiler gates'
        else:
            # Legacy raw outputs permit token/timing recalculation, but not successful operator bits.
            report=read(out/'report.json')
            for variant,row in report['variants'].items():
                ta=times(out/(variant+'-A1'),cases[:2]);tb=times(out/(variant+'-B1'),cases[:2])
                computed={c['id']:screen(dict(A1=ta[c['id']],B1=tb[c['id']])) for c in cases[:2]}
                compare(computed,row['loads'])
            a['numerical_review']='UNVERIFIABLE: successful operator bit evidence absent; historical only'
        a['report_max_abs_difference']=max(compare(report,read(out/'report.json')),
            compare(report,read(root/(name+'.offline-review.json'))))
        a['loads']={v:r['loads'] for v,r in report['variants'].items()}
        audit['sessions'][name]=a
    return audit

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--evidence',type=Path,required=True)
    p.add_argument('--original-dir',type=Path)
    p.add_argument('--out',type=Path,required=True)
    args=p.parse_args();write(args.out,inspect(args.evidence,args.original_dir))
    print('PASS: returned source, manifests, public tokens, raw v2 bits, compiler gates and screen statistics')
