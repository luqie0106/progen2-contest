#!/usr/bin/env python3
"""Audit a returned pre-scale run on CPU using saved FP32 bytes, no Torch."""
import argparse
import array
import collections
import io
import itertools
import pickle
import struct
import zipfile
import hashlib
import json
import math
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))
import run_correctness as frozen



class Tensor:
    def __init__(self, storage, offset, shape, stride, requires_grad, hooks):
        assert not requires_grad and not hooks
        assert len(shape)==len(stride) and all(n>0 for n in shape)
        assert offset>=0 and all(n>=0 for n in stride)
        assert offset+sum((n-1)*st for n,st in zip(shape,stride))<len(storage)
        self.storage,self.offset,self.shape,self.stride=storage,offset,shape,stride
    def value(self,index):
        return self.storage[self.offset+sum(i*s for i,s in zip(index,self.stride))]


def load_tensors(path):
    """FloatStorage-only reader, bounded for full B8/K512 rather than tile dumps."""
    with zipfile.ZipFile(path) as archive:
        prefixes=[n.rsplit('/',1)[0] for n in archive.namelist() if n.endswith('/data.pkl')]
        assert len(prefixes)==1
        prefix=prefixes[0]
        assert archive.read(prefix+'/byteorder')==b'little'
        cache={}
        class Reader(pickle.Unpickler):
            def find_class(self,module,name):
                if (module,name)==('torch._utils','_rebuild_tensor_v2'):return Tensor
                if (module,name)==('torch','FloatStorage'):return 'f32-storage'
                if (module,name)==('collections','OrderedDict'):return collections.OrderedDict
                raise pickle.UnpicklingError('Unapproved global '+module+'.'+name)
            def persistent_load(self,pid):
                kind,dtype,key,location,count=pid
                assert kind=='storage' and dtype=='f32-storage' and location=='cpu'
                assert isinstance(key,str) and key.isdigit() and 0<count<=8_000_000
                if key not in cache:
                    info=archive.getinfo(prefix+'/data/'+key)
                    assert info.file_size==4*count
                    storage=array.array('f');storage.frombytes(archive.read(info))
                    if sys.byteorder!='little':storage.byteswap()
                    assert storage.itemsize==4 and len(storage)==count
                    cache[key]=storage
                assert len(cache[key])==count
                return cache[key]
        return Reader(io.BytesIO(archive.read(prefix+'/data.pkl'))).load()


def values(tensor):
    result=[tensor.value(index) for index in itertools.product(*(range(n) for n in tensor.shape))]
    assert all(math.isfinite(value) for value in result)
    return result


def bits(numbers):
    return struct.pack('<'+str(len(numbers))+'f',*numbers)

def metrics(a,b):
    diffs=[abs(x-y) for x,y in zip(a,b)]
    return dict(max_abs_error=max(diffs),
        max_rel_error_floor_1e_3=max(d/max(abs(y),1e-3) for d,y in zip(diffs,b)),
        rms_error=math.sqrt(math.fsum(d*d for d in diffs)/len(diffs)),
        violation_count=sum(d>5e-5+5e-5*abs(y) for d,y in zip(diffs,b)))


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('directory',type=Path)
    args=parser.parse_args(); out=args.directory.resolve(strict=True)
    manifest=json.loads((out/'artifact_manifest.json').read_text())
    for name,expected in manifest.items():
        p=(out/name).resolve(strict=True)
        assert p.is_relative_to(out)
        assert hashlib.sha256(p.read_bytes()).hexdigest()==expected,name
    identity=json.loads((out/'handoff_identity.json').read_text())
    for name,expected in identity['files'].items():
        assert hashlib.sha256((out/name).read_bytes()).hexdigest()==expected,name
    before=json.loads((out/'git_before.json').read_text());after=json.loads((out/'git_after.json').read_text())
    assert before==after,'Server Git state drift'
    status=json.loads((out/'status.json').read_text())
    recomputed={}
    for filename,recordname in (('replay_tensors.pt','replay.json'),('failure_tensors.pt',None)):
        if not (out/filename).is_file():continue
        tensors=load_tensors(out/filename)
        a=values(tensors['output']);b=values(tensors['reference'])
        assert len(a)==len(b) and all(math.isfinite(x) for x in a+b)
        measured=metrics(a,b);recomputed[filename]=measured
        if recordname:
            recorded=json.loads((out/recordname).read_text())
        else:
            recorded=json.loads((out/'correctness.jsonl').read_text().splitlines()[-1])
        for key,value in measured.items():
            assert math.isclose(value,recorded[key],rel_tol=1e-12,abs_tol=1e-15),(filename,key)
        assert bits(a)==bits(values(tensors['repeat'])),'Nondeterministic output'
    rows=[json.loads(line) for line in (out/'correctness.jsonl').read_text().splitlines()] if (out/'correctness.jsonl').exists() else []
    expected=[dict(case,fixture=fixture,ordinal=i*5+j) for i,case in enumerate(frozen.cases()) for j,fixture in enumerate(frozen.FIXTURES)]
    for record,case in zip(rows,expected):
        assert all(record[key]==value for key,value in case.items()),'Case order/identity changed'
        assert record['seed']==(20261102 if case['fixture']=='gaussian_20261102' else 20261101)
        if record['passed']:
            assert all(record[k] for k in ('output_finite','repeat_finite','repeat_equal','inputs_unchanged','shape_dtype_stride_match','elementwise_pass','rms_pass'))
            assert record['violation_count']==0 and record['rms_error']<=record['rms_bound']
    assert len(rows)<=185 and all(row['passed'] for row in rows[:-1]),'Suite continued after failure'
    if status['status']=='NUMERICALLY_ACCEPTED_PER_PROTOCOL':
        assert len(rows)==185 and all(row['passed'] for row in rows) and status['replay_passed']
    elif not status.get('replay_passed'):assert not rows,'Suite ran before replay passed'
    print(json.dumps(dict(status=status,records=len(rows),passed=sum(x['passed'] for x in rows),
        recomputed=recomputed,source_commit=identity['candidate_commit'],
        limitation='Saved replay/failure tensors recomputed; successful suite cases rely on recorded checks. No device run.'),indent=2))

if __name__=='__main__':main()
