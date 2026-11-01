#!/usr/bin/env python3
"""Run one frozen A1/C1/C2/A2 full-model experiment; no retries or profiler."""
import argparse
from datetime import datetime,timezone
import os
from pathlib import Path
import subprocess
import sys
import traceback

from mlp_native_common import ROOT,sha,write
from mlp_dispatch_abba_common import CONFIG,unpack_gate2,verify_manifest
from mlp_dispatch_tokens_common import validate_cases
from run_mlp_block_dispatch import checkout_identity,validate_checkout
from run_mlp_dispatch_tokens import verify_implementation
from review_mlp_dispatch_gate2 import review as gate2_review
from review_mlp_dispatch_abba import review


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--gate2-archive',type=Path,default=ROOT/'data/stability-repeat01.raw-results.tar.gz')
    args=p.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    before=checkout_identity();write(out/'identity.json',before);write(out/'config.json',CONFIG)
    (out/'cases.json').write_bytes((ROOT/'public_test_data/public_cases.json').read_bytes())
    processes=[];write(out/'processes.json',processes);error=None
    try:
        validate_checkout(before)
        implementation=verify_implementation(before);write(out/'implementation.json',implementation)
        if not implementation['matches_frozen_implementation']:raise ValueError('Frozen candidate changed')
        from mlp_dispatch_abba_common import read
        validate_cases(read(out,'cases.json')['loads'])
        prior=unpack_gate2(args.gate2_archive.resolve(),out/'gate2-prerequisite')
        gate=gate2_review(prior);write(out/'gate2-review.json',gate)
        if gate['verdict']!='GATE2_PASS':raise ValueError('Accepted Gate2 prerequisite not valid')
        for name in ('tools/benchmark_inference.py','tools/compile_recording.py','tools/run_storage.py','public_test.py'):
            if before['sources'][name]!=read(prior,'identity.json')['sources'][name]:
                raise ValueError('Benchmark helper changed since Gate2: '+name)
        env=dict(os.environ,PYTORCH_TUNABLEOP_ENABLED='0',PYTORCH_TUNABLEOP_TUNING='0',
                 PROGEN_QK_JOINT_ROPE='1',PROGEN_QKV_GROUPED='1',PYTHONHASHSEED=str(CONFIG['seed']))
        for stage in CONFIG['order']:
            if checkout_identity()!=before:raise ValueError('Checkout changed before '+stage)
            command=[sys.executable,'-u',str(ROOT/'tools/mlp_dispatch_abba_worker.py'),
                     '--side',stage[0],'--out',str(out/stage)]
            process=dict(stage=stage,argv=command,started_utc=datetime.now(timezone.utc).isoformat())
            processes.append(process);write(out/'processes.json',processes)
            # Host process snapshots are descriptive context, not proof of an idle DCU.
            with (out/(stage+'.processes.txt')).open('x') as snapshot:
                subprocess.run(['ps','-eo','pid,ppid,stat,etime,args'],stdout=snapshot,check=True)
            print('START',stage,'log='+str(out/(stage+'.log')),flush=True)
            with (out/(stage+'.log')).open('x') as log:
                completed=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            process.update(exit_code=completed.returncode,finished_utc=datetime.now(timezone.utc).isoformat())
            write(out/'processes.json',processes)
            print('FINISH',stage,'exit='+str(completed.returncode),flush=True)
            if completed.returncode:raise RuntimeError('Worker stopped: '+stage+'; preserve evidence, no retry')
            if checkout_identity()!=before:raise ValueError('Checkout changed after '+stage)
        verify_manifest(prior)  # Prerequisite evidence must remain unchanged throughout timing.
    except Exception as exc:
        error=dict(error=str(exc),traceback=traceback.format_exc());write(out/'failure.json',error);traceback.print_exc()
    write(out/'identity-after.json',checkout_identity())
    report=review(out,verify_hashes=False)
    if error:
        report['errors'].append(error['error'])
        if report['decision']!='NUMERICAL_FAILURE':report['decision']='INCONCLUSIVE'
    write(out/'report.json',report)
    write(out/'status.json',dict(decision=report['decision'],full_model_abba='COMPLETED' if not error else 'STOPPED',
                               profiler='NOT_RUN',merge='NOT_DONE'))
    write(out/'evidence-sha256.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()})
    print('EXACT_RUN='+str(out),flush=True);print(report['decision'],flush=True)
    return 0 if report['decision'] in ('PERFORMANCE_CANDIDATE','NO_MEASURABLE_GAIN') else 1


if __name__=='__main__':sys.exit(main())
