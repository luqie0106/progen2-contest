"""Portable FP32 bit evidence; no Torch dependency for independent review."""
import math
from mlp_native_common import sha,write


def tensor_bits(tensor):
    import torch
    if tensor.dtype!=torch.float32:raise ValueError('Expected FP32 numerical evidence')
    return dict(dtype='float32',shape=list(tensor.shape),stride=list(tensor.stride()),
                storage_offset=tensor.storage_offset(),device=str(tensor.device),
                bits=tensor.detach().contiguous().view(torch.int32).cpu().reshape(-1).tolist())


def write_bits(out,name,case,inputs,reference,actual):
    """Also used by CPU fixtures with explicitly synthetic encoded tensors."""
    folder=out/'numerical';folder.mkdir(exist_ok=True)
    path=folder/(name+'.json')
    if path.exists():raise ValueError('Duplicate numerical evidence: '+name)
    write(path,dict(case=case,runtime_sha256=sha(out/'runtime.json'),
                   identity_sha256=sha(out/'identity.json'),inputs=inputs,
                   reference=reference,actual=actual))
    return dict(evidence='numerical/'+path.name,evidence_sha256=sha(path))


def save_case(out,name,case,inputs,reference,actual):
    return write_bits(out,name,case,{k:tensor_bits(v) for k,v in inputs.items()},
                      [tensor_bits(v) for v in reference],[tensor_bits(v) for v in actual])


def verify_case(out,row,name,case,input_names,outputs):
    relative='numerical/'+name+'.json'
    if row.get('evidence')!=relative:raise ValueError('Numerical evidence identity differs')
    path=out/relative
    if not path.is_file() or sha(path)!=row.get('evidence_sha256'):
        raise ValueError('Missing or changed raw numerical evidence')
    import json
    raw=json.loads(path.read_text())
    if (raw['case']!=case or raw['runtime_sha256']!=sha(out/'runtime.json') or
            raw['identity_sha256']!=sha(out/'identity.json')):
        raise ValueError('Numerical evidence source/case binding differs')
    if set(raw['inputs'])!=set(input_names) or len(raw['reference'])!=outputs or len(raw['actual'])!=outputs:
        raise ValueError('Incomplete raw numerical operands/outputs')
    for t in list(raw['inputs'].values())+raw['reference']+raw['actual']:
        if (t['dtype']!='float32' or not t['shape'] or
                any(type(n)!=int or n<=0 for n in t['shape']) or
                len(t['stride'])!=len(t['shape']) or type(t['storage_offset'])!=int or t['storage_offset']<0 or
                len(t['bits'])!=math.prod(t['shape']) or
                any(type(b)!=int or not -(2**31)<=b<2**31 for b in t['bits'])):
            raise ValueError('Malformed raw FP32 bit evidence')
    # Integer comparison preserves signed zero and NaN payloads; no CPU FP arithmetic.
    for expected,actual in zip(raw['reference'],raw['actual']):
        if expected['shape']!=actual['shape'] or expected['bits']!=actual['bits']:
            raise ValueError('NUMERICAL_FAILURE: independently recomputed raw bits differ')
    if row.get('bitwise',row.get('graph_bitwise')) is not True:
        raise ValueError('Saved numerical verdict differs from raw bits')
