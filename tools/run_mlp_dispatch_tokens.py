#!/usr/bin/env python3
"""Fresh A/C token-only processes with logs and immutable evidence; no benchmark."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback

from mlp_native_common import ROOT, git, sha, write
from run_mlp_block_dispatch import checkout_identity, validate_checkout
from mlp_dispatch_tokens_common import IMPLEMENTATION, ARCHIVE_SHA256, ENTRIES, SEED
from review_mlp_dispatch_tokens import review


def verify_implementation(identity):
    prefixes=('baseline/','mlp_block_dispatch/','mlp_native/','mlp_native_decode_only/',
              'qk_joint_rope/','qkv_fp32_optimized/','attention_rope_layout/','attention_core/',
              'rope_fp32_fused/','rope_fp32_fused_mlp/','rope_cache/','rope_expanded/',
              'mlp_fusion/','progen2/models/')
    names=[n for n in identity['sources'] if n.startswith(prefixes) or n in
           ('public_test.py','public_test_data/public_cases.json','tools/benchmark_inference.py')]
    differences=[]
    for name in names:
        frozen=subprocess.check_output(['git','-C',str(ROOT),'show',IMPLEMENTATION+':'+name])
        if hashlib.sha256(frozen).hexdigest()!=identity['sources'][name]: differences.append(name)
    return dict(frozen_implementation=IMPLEMENTATION,prior_archive_sha256=ARCHIVE_SHA256,
                files_checked=names,differences=differences,matches_frozen_implementation=not differences)


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();out=args.out.resolve();out.mkdir(parents=True,exist_ok=False)
    before=checkout_identity();write(out/'identity.json',before)
    (out/'cases.json').write_bytes((ROOT/'public_test_data/public_cases.json').read_bytes())
    write(out/'config.json',dict(seed=SEED,entries=ENTRIES,full_sequences=True,
          observed_replay='Separate full sequence after uninstrumented generation; same code/ops',
          gate2=False,benchmark=False,profiler=False))
    error=None
    try:
        validate_checkout(before)
        provenance=verify_implementation(before);write(out/'implementation.json',provenance)
        if not provenance['matches_frozen_implementation']: raise ValueError('Frozen implementation differs')
        env=dict(os.environ,PYTORCH_TUNABLEOP_ENABLED='0',PYTORCH_TUNABLEOP_TUNING='0',
                 PROGEN_QK_JOINT_ROPE='1',PROGEN_QKV_GROUPED='1',PYTHONHASHSEED=str(SEED))
        for side in ('A','C'):
            command=[sys.executable,'-u',str(ROOT/'tools/mlp_dispatch_token_worker.py'),
                     '--side',side,'--out',str(out/side)]
            write(out/(side+'-command.json'),dict(argv=command,
                  process_environment={k:env[k] for k in ('PYTORCH_TUNABLEOP_ENABLED','PYTORCH_TUNABLEOP_TUNING',
                                                         'PROGEN_QK_JOINT_ROPE','PROGEN_QKV_GROUPED','PYTHONHASHSEED')}))
            print('START',side,'log='+str(out/(side+'.log')),flush=True)
            with (out/(side+'.log')).open('x') as log:
                completed=subprocess.run(command,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            print('FINISH',side,'exit='+str(completed.returncode),flush=True)
            if completed.returncode: raise RuntimeError('Worker failed: '+side+'; see '+side+'.log and status.json')
    except Exception as exc:
        error=dict(error=str(exc),traceback=traceback.format_exc());write(out/'failure.json',error)
    after=checkout_identity();write(out/'identity-after.json',after)
    report=review(out,verify_hashes=False)
    if error:
        report['errors'].append(error['error'])
        if report['verdict']!='TOKEN_FAILURE':report.update(verdict='INCONCLUSIVE',allow_gate2=False)
    write(out/'report.json',report)
    write(out/'status.json',dict(verdict=report['verdict'],allow_gate2=report['allow_gate2'],
          gate2='NOT_RUN',benchmark='NOT_RUN',profiler='NOT_RUN'))
    write(out/'evidence-sha256.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()})
    print(json.dumps({k:v for k,v in report.items() if k not in ('loads','replay_differences')},indent=2))
    return 0 if report['verdict']=='TOKEN_PASS' else 1


if __name__=='__main__':sys.exit(main())
