#!/usr/bin/env python3
"""Offline audit of saved FP32 values; no Torch, installs, GPU or reference change."""
import argparse
import collections
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import pickle
import struct
import tarfile
import zipfile

SCALE=float.fromhex('0x1.a20bd60185886p-4')
ATOL,RTOL=5e-5,5e-5


def f32(value):
    return struct.unpack('<f',struct.pack('<f',value))[0]


class Tensor:
    def __init__(self,storage,offset,shape,stride,requires_grad,hooks):
        assert not requires_grad and not hooks
        self.storage,self.offset,self.shape,self.stride=storage,offset,shape,stride
    def value(self,index):
        return self.storage[self.offset+sum(i*s for i,s in zip(index,self.stride))]
    def row(self,b,h,q):
        return [self.value((b,h,q,d)) for d in range(self.shape[-1])]


def read_tensors(path):
    with zipfile.ZipFile(path) as archive:
        prefix=next(n.rsplit('/',1)[0] for n in archive.namelist() if n.endswith('/data.pkl'))
        assert archive.read(prefix+'/byteorder')==b'little'
        class Reader(pickle.Unpickler):
            def find_class(self,module,name):
                if (module,name)==('torch._utils','_rebuild_tensor_v2'):
                    return Tensor
                if (module,name)==('torch','FloatStorage'):
                    return 'float32-storage'
                if (module,name)==('collections','OrderedDict'):
                    return collections.OrderedDict
                raise pickle.UnpicklingError('Unexpected global '+module+'.'+name)
            def persistent_load(self,pid):
                kind,dtype,key,location,count=pid
                assert kind=='storage' and dtype=='float32-storage' and location=='cpu'
                assert isinstance(key,str) and key.isdigit() and 0<count<2_000_000
                raw=archive.read(prefix+'/data/'+key)
                assert len(raw)==4*count
                return struct.unpack('<'+str(count)+'f',raw)
        return Reader(io.BytesIO(archive.read(prefix+'/data.pkl'))).load()


def coordinates(shape):
    return itertools.product(*(range(d) for d in shape))


def model_output(q,k,v,b,h,row,split_inputs=False):
    query=q.row(b,h,row)
    keys=[k.row(b,h,t) for t in range(k.shape[-2])]
    if split_inputs:
        factor=f32(math.sqrt(SCALE))
        query=[f32(x*factor) for x in query]
        keys=[[f32(x*factor) for x in key] for key in keys]
        # FP64 dot/exp/output on FP32-rounded scaled operands is diagnostic only.
        scores=[math.fsum(x*y for x,y in zip(query,key)) for key in keys]
    else:
        scores=[math.fsum(x*y for x,y in zip(query,key))*SCALE for key in keys]
    maximum=max(scores)
    weights=[math.exp(score-maximum) for score in scores]
    total=math.fsum(weights)
    probabilities=[weight/total for weight in weights]
    values=[v.row(b,h,t) for t in range(v.shape[-2])]
    output=[math.fsum(p*value[d] for p,value in zip(probabilities,values)) for d in range(96)]
    return output,scores,probabilities


def review(directory):
    archive=directory.with_suffix('.tar.gz')
    with tarfile.open(archive) as package:
        count=0
        for member in package.getmembers():
            if member.isfile():
                relative=Path(member.name).relative_to(directory.name)
                assert '..' not in relative.parts
                assert package.extractfile(member).read()==(directory/relative).read_bytes()
                count+=1
    source_hashes=json.loads((directory/'source_manifest.json').read_text())
    for name,digest in source_hashes.items():
        assert hashlib.sha256((directory/name).read_bytes()).hexdigest()==digest
    identity=json.loads((directory/'handoff_identity.json').read_text())
    assert identity['experiment_commit']=='ded495fcb81f0b2ed3bcf38da7f6fd8f9e83559a'
    assert identity['files']==source_hashes
    records=[json.loads(line) for line in (directory/'correctness.jsonl').read_text().splitlines()]
    assert len(records)==10 and all(row['passed'] for row in records[:9]) and not records[9]['passed']
    tensors=read_tensors(directory/'failure_tensors.pt')
    q,k,v,ref,out,repeat=[tensors[n] for n in ('q','k','v','reference','output','repeat')]
    assert all(t.shape==(1,16,32,96) for t in (q,k,v,ref,out,repeat))
    differences=[]
    violations=[]
    all_finite=True
    bitwise_repeat=True
    maximum=(0.0,None)
    maximum_relative=(0.0,None)
    for index in coordinates(out.shape):
        a,b,c=out.value(index),ref.value(index),repeat.value(index)
        all_finite=all_finite and all(math.isfinite(x) for x in (a,b,c))
        bitwise_repeat=bitwise_repeat and struct.pack('<f',a)==struct.pack('<f',c)
        error=abs(a-b)
        ratio=error/(ATOL+RTOL*abs(b))
        differences.append(error*error)
        if ratio>maximum[0]:maximum=(ratio,index)
        relative=error/max(abs(b),1e-3)
        if relative>maximum_relative[0]:maximum_relative=(relative,index)
        if ratio>1:
            violations.append(dict(index=index,output=a,reference=b,error=error,
                                   bound=ATOL+RTOL*abs(b),ratio=ratio))
    assert all_finite and bitwise_repeat
    assert maximum[1]==tuple(records[-1]['worst_tolerance_ratio_index'])
    rms=math.sqrt(math.fsum(differences)/len(differences))
    assert math.isclose(rms,records[-1]['rms_error'],rel_tol=1e-12)
    assert maximum[0]==records[-1]['max_tolerance_ratio']
    # Compare saved outputs to two diagnostic arithmetic models. Neither replaces
    # Math SDPA, and neither reproduces actual device accumulation/exp rounding.
    summaries=[]
    for split in (False,True):
        residuals={name:[] for name in ('reference','candidate')}
        worst=None
        for h in range(16):
            for row in range(32):
                oracle,scores,probabilities=model_output(q,k,v,0,h,row,split)
                for d,value in enumerate(oracle):
                    residuals['reference'].append(abs(ref.value((0,h,row,d))-value))
                    residuals['candidate'].append(abs(out.value((0,h,row,d))-value))
                if (h,row)==maximum[1][1:3]:
                    order=sorted(range(32),key=lambda i:probabilities[i],reverse=True)
                    d=maximum[1][-1]
                    worst=dict(index=maximum[1],diagnostic_output=oracle[d],
                               reference_error=abs(ref.value(maximum[1])-oracle[d]),
                               candidate_error=abs(out.value(maximum[1])-oracle[d]),
                               top_probabilities=[dict(key=i,score=scores[i],probability=probabilities[i]) for i in order[:4]],
                               leading_score_gap=scores[order[0]]-scores[order[1]])
        summaries.append(dict(model='FP32-scaled-operands then FP64 dot/softmax/PV' if split else
                              'FP64 unscaled dot * exact observed scale, softmax/PV',
                              residuals={name:dict(max_abs=max(values),rms=math.sqrt(math.fsum(x*x for x in values)/len(values)))
                                         for name,values in residuals.items()},worst_row=worst))
    return dict(verdict='NUMERICAL_FAILURE',archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),
                archive_files=count,source_hashes=source_hashes,identity=identity,
                completed_cases=9,recorded_cases=10,planned_cases=185,timing_run=False,
                remaining_unexecuted=175,all_saved_outputs_finite=all_finite,
                repeat_bitwise_equal=bitwise_repeat,max_tolerance_ratio=maximum[0],rms_error=rms,
                max_relative_error_floor_1e_3=maximum_relative[0],
                worst_relative_index=maximum_relative[1],
                worst_relative_reference=ref.value(maximum_relative[1]),
                worst_relative_candidate=out.value(maximum_relative[1]),
                violating_element_count=len(violations),violations=violations,
                passing_case_max_abs=max(r['max_abs_error'] for r in records[:9]),
                diagnostic_models=summaries,
                limitation='Diagnostic FP64 models are not replacement acceptance references and do not establish vendor native arithmetic or kernel instruction order.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    args=parser.parse_args()
    print(json.dumps(review(args.directory.resolve()),indent=2))
