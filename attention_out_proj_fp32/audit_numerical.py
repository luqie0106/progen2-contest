"""Independently replay saved output comparisons on CPU; no GEMM execution."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--numerical', type=Path, required=True)
    parser.add_argument('--inventory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    import torch
    torch.set_num_threads(1)
    data = json.loads(args.numerical.read_text())
    inventory = json.loads(args.inventory.read_text())
    if data['inventory_sha256'] != hashlib.sha256(args.inventory.read_bytes()).hexdigest():
        raise ValueError('Inventory identity mismatch')
    if data['status'] != 'numerical_only_complete' or data['build_returncode'] or data['create_status'] or data['destroy_status']:
        raise ValueError('Incomplete numerical stage')
    for name, expected in data['source_sha256'].items():
        blob = subprocess.check_output(['git','-C',str(ROOT),'show',data['commit']+':attention_out_proj_fp32/'+name])
        if hashlib.sha256(blob).hexdigest() != expected:
            raise ValueError('Source mismatch')
    parent = args.numerical.parent
    if hashlib.sha256((parent/'native_numerical.so').read_bytes()).hexdigest() != data['binary_sha256']:
        raise ValueError('Binary mismatch')
    decode = [row for row in inventory['cases'] if row['key'][2]=='decode']
    if len(decode)!=12:
        raise ValueError('Missing decode inputs')
    common = sorted(set.intersection(*(set(row['indices']) for row in decode)))
    expected = common if len(common)<=8 else [common[round(i*(len(common)-1)/7)] for i in range(8)]
    if expected!=data['candidates']:
        raise ValueError('Candidate set mismatch')
    result = dict(commit=data['commit'], independent_cpu_comparisons=[], by_M={},
                  performance_measured=False, conclusion='NEED MORE EVIDENCE')
    def compare(y, ref):
        if y.dtype!=torch.float32 or ref.dtype!=torch.float32 or y.shape!=ref.shape:
            raise ValueError('Output shape/dtype mismatch')
        delta=(y-ref).abs()
        return dict(finite=bool(y.isfinite().all() & ref.isfinite().all()),
                    differing_elements=int((y.view(torch.int32)!=ref.view(torch.int32)).sum()),
                    max_abs=float(delta.max()),
                    max_rel=float((delta/ref.abs().clamp_min(torch.finfo(torch.float32).tiny)).max()))
    observations = defaultdict(list)
    for row in data['observations']:
        observations[(tuple(row['key']),row['solution'])].append(row)
    for case_index,item in enumerate(decode):
        key=tuple(item['key'])
        ref=torch.load(parent/f'default_reference_{case_index:02d}.pt',map_location='cpu',weights_only=True)
        if not bool(ref.isfinite().all()):
            raise ValueError('Nonfinite Default reference')
        controls=[row for row in data['default_controls'] if tuple(row['key'])==key]
        if len(controls)!=2 or {row['repeat'] for row in controls}!={0,1}:
            raise ValueError('Incomplete Default controls')
        for row in controls:
            y=torch.load(parent/f"default_control_{case_index:02d}_{row['repeat']}.pt",map_location='cpu',weights_only=True)
            actual=compare(y,ref)
            if any(actual[k]!=row[k] for k in actual):
                raise ValueError('Default numerical report mismatch')
            result['independent_cpu_comparisons'].append(dict(kind='default',key=item['key'],repeat=row['repeat'],**actual))
        for solution in expected:
            rows=observations[(key,solution)]
            if not rows or [row['repeat'] for row in rows]!=list(range(len(rows))) or len(rows)>3:
                raise ValueError('Missing, duplicate or out-of-order candidate observation')
            passed=True
            for row in rows:
                if row['status']:
                    passed=False
                    continue
                name=f"candidate_{case_index:02d}_{solution}_{row['repeat']}.pt"
                if row['output']!=name:
                    raise ValueError('Candidate output identity mismatch')
                y=torch.load(parent/name,map_location='cpu',weights_only=True)
                actual=compare(y,ref)
                if any(actual[k]!=row[k] for k in actual):
                    raise ValueError('Candidate numerical report mismatch')
                passed=passed and actual['finite'] and actual['differing_elements']==0
                result['independent_cpu_comparisons'].append(dict(kind='candidate',key=item['key'],solution=solution,repeat=row['repeat'],**actual))
            if passed and len(rows)!=3:
                raise ValueError('Passed first comparison without required repeat observations')
    for m in sorted({item['M'] for item in decode}):
        keys={tuple(item['key']) for item in decode if item['M']==m}
        survivors=[]
        for solution in expected:
            rows=[row for row in data['observations'] if tuple(row['key']) in keys and row['solution']==solution]
            if len(rows)==3*len(keys) and all(row['status']==0 and row.get('finite') and row.get('differing_elements')==0 for row in rows):
                survivors.append(solution)
        result['by_M'][str(m)]=dict(real_cases=len(keys),bitwise_survivors=survivors)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps(dict(comparisons=len(result['independent_cpu_comparisons']),by_M=result['by_M'])))


if __name__=='__main__':
    main()
