"""One independent four-load ABBA with the predeclared integration gate."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import graph_dataflow_compiled_tail.screen as screen

VALIDATED = '4a3c4dbeecd1876865fa4d4cb5454cd80f25360a'
BASE = '3321e466a48562fc950f95c0ad7b91ebb06f97cc'
COMPUTE = ['graph_dataflow_compiled_tail/solution.py','graph_dataflow_fusion',
           'compiled_decode_tail/probe.py','cross_module_gemm','full_step_graph',
           'mlp_block_dispatch','mlp_native','mlp_fusion','qk_joint_rope','qkv_grouped',
           'attention_rope_layout','rope_expanded','rope_cache','progen2/models',
           'baseline/solution.py','public_test.py','tools/benchmark_inference.py']
POLICY = {'order':['A1','B1','B2','A2'], 'warmup':3, 'repeat':5,
          'rule':'each load >=1% reduction, both mirrored pairs positive, max(B)<min(A); total B<A',
          'retries':False, 'merge':'only after MERGE_ACCEPT'}
screen.POLICY = POLICY
screen_review = screen.review


def review(out):
    result = screen_review(out)
    cases = screen.read(out/'cases.json')['loads']
    for stage in ('A1','B1','B2','A2'):
        progress = screen.read(out/stage/'observed-progression.json')
        for case in cases:
            wanted = {'batch':case['batch_size'], 'prefix':case['prefix_tokens'], 'generated':case['new_tokens']}
            rows = [row for row in progress if row['request'] == wanted]
            if len(rows) < 8 or any(row['capture_count'] != rows[0]['capture_count'] or row['kv_pointers'] != rows[0]['kv_pointers'] for row in rows):
                raise ValueError('Missing requests or measured recapture/KV reallocation: '+stage+' '+case['id'])
        before = screen.read(out/stage/'environment-before.json')
        after = screen.read(out/stage/'environment-after.json')
        if any(before[k] != after[k] for k in ('torch','hip','arch','precision','tunable')):
            raise ValueError('Runtime precision or environment changed: '+stage)
    for row in result['loads']:
        v = row['raw_seconds']
        a, b = v['A1']+v['A2'], v['B1']+v['B2']
        row['mirrored_positive'] = [statistics.mean(v['B1']) < statistics.mean(v['A1']),
                                    statistics.mean(v['B2']) < statistics.mean(v['A2'])]
        row['samples_separated'] = max(b) < min(a)
        row['passed'] = row['reduction_pct'] >= 1.0 and all(row['mirrored_positive']) and row['samples_separated']
    accepted = all(row['passed'] for row in result['loads']) and result['candidate_total_s'] < result['control_total_s']
    result.update(decision='MERGE_ACCEPT' if accepted else 'NO_GAIN', rule=POLICY['rule'],
                  scope='independent formal A1/B1/B2/A2; not official contest score',
                  integration_merge='not yet performed')
    return result


def check_sources(out):
    head = screen.git('rev-parse','HEAD')
    subprocess.run(['git','merge-base','--is-ancestor',VALIDATED,head],cwd=ROOT,check=True)
    subprocess.run(['git','merge-base','--is-ancestor',BASE,head],cwd=ROOT,check=True)
    subprocess.run(['git','diff','--quiet',VALIDATED,head,'--',*COMPUTE],cwd=ROOT,check=True)
    return {'validated_screen_sha':VALIDATED, 'execution_sha':head,
            'integration_control_sha':BASE, 'unchanged_computing_paths':COMPUTE}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--reuse-tokens',type=Path)
    parser.add_argument('--review',action='store_true')
    args = parser.parse_args()
    screen.review = review
    if args.review:
        print(json.dumps(review(args.out),indent=2))
    else:
        if args.reuse_tokens is None:
            parser.error('--reuse-tokens is required')
        args.out.mkdir(parents=True,exist_ok=True)
        try:
            screen.write(args.out/'source-reuse.json',check_sources(args.out))
            screen.main(args.out,args.reuse_tokens)
        except Exception as exc:
            screen.write(args.out/'report.json',{'decision':'BLOCKED','error':str(exc),'traceback':traceback.format_exc()})
            traceback.print_exc()
            sys.exit(1)
