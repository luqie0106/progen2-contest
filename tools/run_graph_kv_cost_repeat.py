"""Run phase-one component orders F/R/R/F in separate serial HIP processes."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', required=True)
    parser.add_argument('--tokenizer', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    # Match the frozen native benchmark policy before the child imports Torch.
    # Keep the worker's runtime guard: do not suppress failed validation.
    policy = {'PYTORCH_TUNABLEOP_ENABLED':'0', 'PYTORCH_TUNABLEOP_TUNING':'0'}
    child_env = dict(os.environ, **policy)
    print('CHILD_RUNTIME_POLICY '+json.dumps(policy,sort_keys=True),flush=True)
    identity = dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        child_runtime_policy=policy,
        inherited_tunable_environment={k:os.environ.get(k) for k in policy},
        status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),
        sources={name:hashlib.sha256((ROOT/name).read_bytes()).hexdigest() for name in
                 ('tools/audit_graph_kv_cost.py','tools/run_graph_kv_cost_repeat.py',
                  'full_step_graph/solution.py')})
    (out/'identity.json').write_text(json.dumps(identity,indent=2)+'\n')
    reports = []
    for index, order in enumerate(('forward','reverse','reverse','forward'),1):
        name = '%d-%s'%(index,order)
        command = [sys.executable,'-u',str(ROOT/'tools/audit_graph_kv_cost.py'),
            '--model-dir',str(Path(args.model_dir).resolve()),
            '--tokenizer',str(Path(args.tokenizer).resolve()),
            '--out',str(out/name),'--order',order]
        print('START '+name,flush=True)
        with (out/(name+'.log')).open('w') as log:
            log.write('CHILD_RUNTIME_POLICY '+json.dumps(policy,sort_keys=True)+'\n')
            log.flush()
            result = subprocess.run(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=child_env)
        if result.returncode:
            raise RuntimeError('STOP: %s exited %d; see full log'%(name,result.returncode))
        reports.append(json.loads((out/name/'audit.json').read_text()))
        print('DONE '+name,flush=True)
    # This remains a component screen. Do not relabel it a bucket benchmark.
    summary = dict(status='PHASE1_REPEAT_COMPONENT_ESTIMATES',processes=[dict(
        order=r['order'],generation_s=r['generation_s'],
        fraction=r['estimated_attention_fraction'],
        medians_ms={str(row['length']):row['median_ms'] for row in r['sdpa_27_layer_estimates']})
        for r in reports],warning='No bucket implementation or full-graph SDPA attribution')
    if any(hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=value
           for name,value in identity['sources'].items()):
        raise RuntimeError('Source changed during repeat')
    (out/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2),flush=True)


if __name__ == '__main__':
    main()
