#!/usr/bin/env python3
"""Read-only CPU audit of the one returned pre-scale candidate, never runs device math."""
import argparse
import collections
import hashlib
import itertools
import json
import math
from pathlib import Path
import re
import struct
import subprocess
import sys
import tarfile

REPO=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(REPO/'experiments/fp32_flash_attention'))
import review_prescale as review


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path)
    args=parser.parse_args();out=args.directory.resolve(strict=True)
    subprocess.run([sys.executable,'-B',str(REPO/'experiments/fp32_flash_attention/review_prescale.py'),str(out)],check=True,stdout=subprocess.PIPE)
    archive=out.with_suffix('.tar.gz')
    archived=[]
    with tarfile.open(archive) as tar:
        for entry in tar.getmembers():
            if not entry.isfile():continue
            relative=Path(entry.name).relative_to(out.name)
            assert '..' not in relative.parts
            data=tar.extractfile(entry).read()
            assert data==(out/relative).read_bytes(),str(relative)
            archived.append(str(relative))
    manifest=json.loads((out/'artifact_manifest.json').read_text())
    assert set(archived)==set(manifest)|{'artifact_manifest.json'}
    identity=json.loads((out/'handoff_identity.json').read_text())
    for name,digest in identity['files'].items():
        path='experiments/fp32_flash_attention/'+('diagnose/' if name=='resource_preflight.py' else '')+name
        blob=subprocess.check_output(['git','show',identity['candidate_commit']+':'+path],cwd=REPO)
        assert blob==(out/name).read_bytes() and hashlib.sha256(blob).hexdigest()==digest
    rows=[json.loads(line) for line in (out/'correctness.jsonl').read_text().splitlines()]
    failed=rows[-1];assert not failed['passed']
    tensors=review.load_tensors(out/'failure_tensors.pt')
    violations=[]
    for index in itertools.product(*(range(n) for n in tensors['output'].shape)):
        a,b=tensors['output'].value(index),tensors['reference'].value(index)
        error=abs(a-b);bound=5e-5+5e-5*abs(b)
        if error>bound:violations.append(dict(index=list(index),candidate=a,reference=b,abs_error=error,bound=bound,ratio=error/bound))
    old=review.load_tensors(out.parent/'20261101T014445Z-correctness-t8v7b9hk/failure_tensors.pt')
    replay=review.load_tensors(out/'replay_tensors.pt')
    replay_input={n:review.bits(review.values(old[n]))==review.bits(review.values(replay[n])) for n in 'qkv'}
    assert all(replay_input.values())
    assert review.bits(review.values(old['reference']))==review.bits(review.values(replay['reference']))
    # FP64 model of saved operands, for sensitivity context only; not an acceptance reference.
    focus=tuple(violations[0]['index']);batch,head,_,dim=focus
    a=0.319471538066864;scale=float.fromhex('0x1.a20bd60185886p-4')
    f32=lambda x:struct.unpack('<f',struct.pack('<f',x))[0]
    q=[tensors['q'].value((batch,head,0,d)) for d in range(96)]
    models=[]
    for pre in (False,True):
        scores=[]
        for key in range(512):
            k=[tensors['k'].value((batch,head,key,d)) for d in range(96)]
            scores.append(math.fsum(f32(x*a)*f32(y*a) for x,y in zip(q,k)) if pre else math.fsum(x*y for x,y in zip(q,k))*scale)
        m=max(scores);e=[math.exp(x-m) for x in scores];den=math.fsum(e);p=[x/den for x in e]
        output=math.fsum(p[key]*tensors['v'].value((batch,head,key,dim)) for key in range(512))
        top=sorted(range(512),key=lambda i:scores[i],reverse=True)[:4]
        models.append(dict(origin='CPU_FP64_model_of_saved_FP32_operands_not_device_scores',prescale_operands=pre,output=output,
            candidate_minus_model=violations[0]['candidate']-output,reference_minus_model=violations[0]['reference']-output,
            leading_keys=[dict(key=k,score=scores[k],probability=p[k],v=tensors['v'].value((batch,head,k,dim))) for k in top],
            leading_score_gap=scores[top[0]]-scores[top[1]]))
    compiler=[]
    for p in sorted((out/'compiler_text').glob('*.ttir')):
        text=p.read_text();base=p.with_suffix('');meta=json.loads(base.with_suffix('.json').read_text())
        asm=base.with_suffix('.amdgcn').read_text();llvm=base.with_suffix('.llir').read_text()
        assert '0.319471538' in text and '0.102062' not in text
        assert meta['default_dot_input_precision']=='ieee' and not meta['enable_fp_fusion'] and not meta['allow_flush_denorm']
        compiler.append(dict(name=p.name,ttir_sha256=sha(p),llvm_sha256=sha(base.with_suffix('.llir')),
            kernel=meta['name'],prescale_constant_present=True,postscale_constant_absent=True,
            dot_count=text.count('tt.dot '),fp32_mulf_count=len(re.findall(r'arith\.mulf .*f32',text)),
            non_fp32_float_types=sorted(set(re.findall(r'\bf(?:16|64)\b|\bbf16\b',text))),
            llvm_fast_math_ops=len(re.findall(r'\b(?:fmul|fadd|fsub|fdiv)\s+(?:fast|reassoc|contract)\b',llvm)),
            vgpr=re.findall(r'\.amdhsa_next_free_vgpr\s+(\d+)',asm),
            scratch=re.findall(r'\.amdhsa_private_segment_fixed_size\s+(\d+)',asm),
            kv512_decode=(meta['name']=='_decode' and 'arith.constant 786432 : i32' in text and 'arith.constant 512 : i32' in text)))
    result=dict(run=out.name,status='NUMERICAL_FAILURE',source_commit=identity['candidate_commit'],archive_sha256=sha(archive),archived_files=len(archived),
        artifacts_sha256={name:sha(out/name) for name in ('failure_tensors.pt','replay_tensors.pt','artifact_manifest.json','correctness.jsonl')},
        source_blobs_match_commit=True,archive_files_match_expanded=True,manifest_verified=True,git_before_after_equal=True,
        environment=json.loads((out/'config.json').read_text()),host_environment=json.loads((out/'environment_host.json').read_text()),
        replay=json.loads((out/'replay.json').read_text()),replay_saved_inputs_independently_bitwise_equal=replay_input,
        records=len(rows),passed=sum(row['passed'] for row in rows),failed=1,not_run=185-len(rows),
        prefill=dict(executed=sum(row['q']>1 for row in rows),passed=sum(row['q']>1 and row['passed'] for row in rows)),
        decode=dict(executed=sum(row['q']==1 for row in rows),passed=sum(row['q']==1 and row['passed'] for row in rows)),
        first_failure=failed,violations=violations,
        maxima_over_executed_records={key:max(row[key] for row in rows) for key in ('max_abs_error','rms_error','max_rel_error_floor_1e_3','max_tolerance_ratio')},
        compiled_specializations=compiler,fp64_models=models,
        unknowns=['Actual failing Decode scores/Softmax/Online intermediates were not saved',
                  'No old post-scale Decode result for this same saved failing input',
                  'Remaining10 cases and all performance/model results unmeasured'],
        next_action='PAUSE_FP32_FLASH_AND_PRIORITIZE_MLP_GEMM_NO_MORE_DEVICE_VARIANTS')
    print(json.dumps(result,indent=2,allow_nan=False))

if __name__=='__main__':main()
