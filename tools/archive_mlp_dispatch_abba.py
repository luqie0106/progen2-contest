#!/usr/bin/env python3
"""Read-only archival review of full-model01; never executes a model."""
import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import statistics as S
import subprocess
import tarfile
import tempfile

from mlp_native_common import ROOT,sha,write
from mlp_dispatch_abba_common import CONFIG,GATE2_SESSION,read
from review_mlp_dispatch_abba import review
from review_mlp_block_dispatch import equal

ARCHIVE_SHA='cefcfe30db1e196ae8af39500fcc9fc5dcc37ee1aef9a9c78367078069430715'
SESSION='results/mlp-dispatch-abba/full-model01'


def archive_review(archive,out):
    if sha(archive)!=ARCHIVE_SHA:raise ValueError('Unexpected original archive SHA256')
    if out.exists():raise FileExistsError(out)
    with tempfile.TemporaryDirectory(prefix='mlp-full-model-archive-') as d:
        with tarfile.open(archive) as tf:
            for m in tf.getmembers():
                n=Path(m.name)
                if n.is_absolute() or '..' in n.parts or not(m.isdir() or m.isfile()):
                    raise ValueError('Unsafe archive entry: '+m.name)
            tf.extractall(d)
        root=Path(d)/SESSION;report=review(root)
        # Reuse existing cross-Python float comparison, without altering any verdict.
        for saved in (read(root,'report.json'),read(root.parent,'full-model01.offline-review.json')):
            if not equal(report,saved):raise ValueError('Saved/local independent reports differ')
        if report['decision']!='PERFORMANCE_CANDIDATE' or report['errors']:
            raise ValueError('Unexpected verdict for this frozen evidence archive')
        before=read(root,'identity.json')
        if before['head']!='f4c29c5eb105757cab7aa4517f520af90057d7bb':
            raise ValueError('Unexpected runtime HEAD')
        for name,digest in before['sources'].items():
            data=subprocess.check_output(['git','-C',str(ROOT),'show',before['head']+':'+name])
            if hashlib.sha256(data).hexdigest()!=digest:raise ValueError('Recorded source differs from Git: '+name)
        processes=read(root,'processes.json')
        if any(datetime.fromisoformat(a['finished_utc'])>datetime.fromisoformat(b['started_utc'])
               for a,b in zip(processes,processes[1:])):raise ValueError('Benchmark processes overlapped')
        diagnostics=[];samples=[]
        for row in report['loads']:
            t=row['times'];m={stage:S.mean(xs) for stage,xs in t.items()}
            diagnostics.append(dict(load=row['load'],label='POST-HOC DIAGNOSTIC',stage_means_s=m,
                                    pair_reduction_percent=[100*(1-m[c]/m[a]) for a,c in [('A1','C1'),('A2','C2')]],
                                    A2_vs_A1_percent=100*(m['A2']/m['A1']-1),
                                    C2_vs_C1_percent=100*(m['C2']/m['C1']-1),
                                    min_A_minus_max_C_s=min(t['A1']+t['A2'])-max(t['C1']+t['C2'])))
        for stage in CONFIG['order']:
            paths=list((root/stage/'raw').glob('*/result.json'))
            if len(paths)!=1:raise ValueError('Ambiguous benchmark result')
            for load in read(paths[0].parent,paths[0].name)['loads']:
                for sample in load['runs']:
                    samples.append(dict(stage=stage,load=load['load_id'],**{k:sample[k] for k in
                                        ('iteration','time_s','same','total','pid','started_utc','finished_utc')}))
        prior=root/'gate2-prerequisite'/GATE2_SESSION
        audit=dict(decision=report['decision'],archive=str(archive.relative_to(ROOT)),archive_sha256=ARCHIVE_SHA,
                   session=SESSION,runtime_head=before['head'],branch=before['branch'],
                   git_source_blobs_verified=len(before['sources']),
                   evidence_files_verified=len(read(root,'evidence-sha256.json')),
                   prerequisite_evidence_files_verified=len(read(prior,'evidence-sha256.json')),
                   identity_before_after_equal=before==read(root,'identity-after.json'),
                   local_matches_runner_and_server_review=True,
                   float_comparison='Existing review_mlp_block_dispatch.equal; verdicts/counts exact, floating roundoff only',
                   processes=processes,measured_calls=len(samples),warmup_calls=48,
                   report=report,post_hoc_diagnostics=diagnostics,
                   limitation='One ABBA group, two fresh processes per side; not cross-session stability or an official score',
                   merge='NOT_DONE',profiler='NOT_RUN',
                   script='tools/archive_mlp_dispatch_abba.py',script_sha256=sha(Path(__file__)))
        out.mkdir(parents=True,exist_ok=False)
        write(out/'audit.json',audit);write(out/'recomputed-report.json',report)
        with (out/'timings.csv').open('x',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(samples[0]),lineterminator='\n');w.writeheader();w.writerows(samples)
        with (out/'loads.csv').open('x',newline='') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow(['load','A_mean_s','C_mean_s','reduction_percent','pair1_C_minus_A_s','pair2_C_minus_A_s','separated_samples','A_cv','C_cv'])
            for r in report['loads']:
                w.writerow([r['load'],r['A_mean_s'],r['C_mean_s'],r['reduction_percent'],*r['paired_C_minus_A_s'],r['separated_samples'],r['A_cv'],r['C_cv']])
        snapshot=out/'raw';snapshot.mkdir()
        for p in root.rglob('*'):
            rel=p.relative_to(root)
            if (p.is_file() and rel.parts[0]!='gate2-prerequisite' and p.name!='cases.json'
                    and p.suffix in ('.json','.jsonl','.log')):
                target=snapshot/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(p.read_bytes())
        for suffix in ('.log','.offline-review.json'):
            name='full-model01'+suffix;(snapshot/name).write_bytes((root.parent/name).read_bytes())
    if sha(archive)!=ARCHIVE_SHA:raise ValueError('Original archive changed')
    print(json.dumps({k:audit[k] for k in ('decision','runtime_head','git_source_blobs_verified','evidence_files_verified','measured_calls')},indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('archive',type=Path)
    p.add_argument('--out',type=Path,required=True);a=p.parse_args();archive_review(a.archive.resolve(),a.out.resolve())
