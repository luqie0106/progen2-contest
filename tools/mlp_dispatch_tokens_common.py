"""Frozen full-token acceptance policy; no inference or performance measurements."""
from collections import Counter

IMPLEMENTATION = '3c7075a5b47bc36589a976184143451ef9bb2f6c'
ARCHIVE_SHA256 = '953d12949f83a292687368a28f30bcec9e75a9f0428b20c7d1bc49d2fad8b072'
SEED = 20261101
WORKLOADS = [(1,32,256), (8,32,256), (4,32,512), (4,512,64)]
ENTRIES = {'A': 'qk_joint_rope', 'C': 'mlp_block_dispatch'}


def validate_cases(cases):
    if [(c['batch_size'],c['prefix_tokens'],c['new_tokens']) for c in cases] != WORKLOADS:
        raise ValueError('Formal four workload shapes/order differ')
    if len({c['id'] for c in cases}) != 4: raise ValueError('Duplicate workload IDs')


def compare_tokens(case, a, c):
    batch, length = case['batch_size'], case['new_tokens']
    for value in (a,c):
        if len(value)!=batch or any(len(row)!=length for row in value):
            raise ValueError('Incomplete sequence; cannot compare truncated output')
    diffs = [dict(load=case['id'],sample=i,position=j,A_token=x,C_token=y,
                  prefix=case['prefixes'][i])
             for i,(aa,cc) in enumerate(zip(a,c)) for j,(x,y) in enumerate(zip(aa,cc)) if x!=y]
    total=batch*length
    return dict(load=case['id'],same=total-len(diffs),total=total,
                consistency_rate=(total-len(diffs))/total,
                first_difference=diffs[0] if diffs else None,differences=diffs,
                indexing='zero-based sample and generated-token position')


def verify_routes(case, side, rows):
    observed = Counter()
    for row in rows:
        key=(row['layer'],row['phase'],row['role'],row['path'])
        if key in observed or row['calls']<=0: raise ValueError('Duplicate/invalid route row')
        if row['M'] != case['batch_size']*(case['prefix_tokens'] if row['phase']=='prefill' else 1):
            raise ValueError('Unexpected observed M')
        observed[key]=row['calls']
    expected=Counter()
    for layer in range(27):
        for role in ('fc_in','fc_out'):
            expected[layer,'prefill',role,'aten']=1
            expected[layer,'decode',role,'native' if side=='C' else 'aten']=case['new_tokens']-1
    if observed != expected: raise ValueError('Actual native/ATen entrances differ from expected full sequence')
    return dict(passed=True, layers=27, prefill_calls=54,
                decode_calls=54*(case['new_tokens']-1), native_decode=side=='C')
