"""Full-token validation then a quick full-generation screen; formal is explicit."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def write(path, value):
    path.write_text(json.dumps(value,indent=2)+'\n')


def worker(args):
    import public_test
    public_test.configure_runtime()
    import torch
    from mlp_native_environment import environment,require_runtime
    env = environment(torch);require_runtime(torch,env)
    if (torch.cuda.get_device_name()!='BW' or not str(env['arch']).startswith('gfx936')
            or torch.__version__.split('+')[0]!='2.4.1' or torch.version.hip!='6.1.25065'):
        raise RuntimeError('Require real BW gfx936 / Torch 2.4.1 / HIP 6.1.25065')
    torch.manual_seed(1729);torch.cuda.manual_seed_all(1729)
    if args.side=='A':
        from cross_module_gemm.solution import Solution
    elif args.candidate=='generic':
        from graph_kv_bucketing.solution import Solution
    else:
        from b4_bucket_cross_gemm.solution import Solution
    s = Solution(args.model_dir,args.tokenizer)
    captures=[]
    original_capture=s._capture
    def capture():
        torch.cuda.synchronize();started=time.perf_counter()
        original_capture()
        torch.cuda.synchronize()
        captures.append(time.perf_counter()-started)
    s._capture=capture
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    if args.load:cases = [c for c in cases if c['id']==args.load]
    if not cases:raise ValueError('No load selected')
    folder=Path(args.out);folder.mkdir(parents=True,exist_ok=False)
    write(folder/'environment.json',env)
    records=[]
    def call(case,prefixes,phase):
        s.reset() if args.mode=='bench' else None
        before=s._capture_count
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        started=time.perf_counter()
        output=s.generate(prefixes,case['new_tokens'])
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-started
        allocated=torch.cuda.max_memory_allocated();reserved=torch.cuda.max_memory_reserved()
        d=s.diagnostics()
        p,g=case['prefix_tokens'],case['new_tokens']
        if args.side=='B' and args.candidate=='routed':
            if d['bucket_route_active']!=(case['batch_size']==4 and p==32 and g==512):
                raise RuntimeError('STOP: wrong shape dispatch route')
            if args.protocol=='regression' and (d['bucket_route_active'] or d['capture_count']!=1):
                raise RuntimeError('STOP: regression case did not use one fixed Graph')
        if args.side == 'B' and d['bucket_route_active']:
            pointers = d['bucket_kv_pointers']
            if (pointers[288] != pointers[544] or pointers[544] != d['kv_pointers']
                    or d['bucket_usage'] != dict(short=256, long=255, switches=1)):
                raise RuntimeError('STOP: bucket KV sharing or replay sequence invalid')
        if d['counter']!=g or d['position']!=p+g-1 or d['visible']!=p+g-1:
            raise RuntimeError('STOP: graph state corrupted')
        if not d['all_kv_fp32'] or d['replay_calls']!=g-1:raise RuntimeError('STOP: invalid graph runtime')
        if phase=='measured' and s._capture_count!=before:raise RuntimeError('STOP: capture inside measured call')
        token_ids=s._tokens[:,:g].cpu().tolist()
        row=dict(load=case['id'],phase=phase,elapsed_s=elapsed,output=output,token_ids=token_ids,
                 diagnostics=d,capture_delta=s._capture_count-before,peak_allocated_bytes=allocated,
                 capture_method_seconds=list(captures),
                 peak_reserved_bytes=reserved,effective_kv_range=[p+1,p+g-1])
        records.append(row);write(folder/'records.json',records)
        if prefixes==case['prefixes'] and output!=case['reference_outputs']:
            raise RuntimeError('STOP: full public token mismatch')
        return row
    for case in cases:
        if args.mode=='tokens':
            # No caller reset: same-shape different contents A/B/A, then other shapes.
            call(case,case['prefixes'],'numerical')
            call(case,case['warmup_prefixes'],'different_input')
            call(case,case['prefixes'],'repeat_input')
        else:
            for _ in range(3 if args.protocol=='formal' else 1):call(case,case['warmup_prefixes'],'warmup')
            for _ in range(5 if args.protocol=='formal' else 2):call(case,case['prefixes'],'measured')
    if args.mode=='tokens' and args.candidate=='routed' and not args.load:
        long_case=next(c for c in cases if c['id']=='load3_b4_l32_g512')
        prompt_case=next(c for c in cases if c['id']=='load4_b4_l512_g64')
        same_capacity=dict(prompt_case,new_tokens=32,
                           reference_outputs=[s[:32] for s in prompt_case['reference_outputs']])
        # Both have B4/C544 but different routes; a capacity-only key is unsafe.
        call(long_case,long_case['prefixes'],'route_to_bucket')
        call(same_capacity,same_capacity['prefixes'],'route_same_capacity_fixed')
        call(long_case,long_case['prefixes'],'route_back_bucket')
    write(folder/'complete.json',dict(status='PASS',side=args.side,mode=args.mode))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',required=True)
    parser.add_argument('--tokenizer',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--candidate',choices=('routed',),default='routed')
    parser.add_argument('--protocol',choices=('quick','formal','regression'),default='quick',
                        help='Default quick stops after B4 screen; formal retains frozen ABBA+BAAB')
    parser.add_argument('--token-evidence',help='Previously verified routed evidence folder; regression only')
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--mode',choices=('tokens','bench'),default='tokens')
    parser.add_argument('--side',choices=('A','B'))
    parser.add_argument('--load')
    args=parser.parse_args()
    if args.worker:return worker(args)
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=False)
    policy={'PYTORCH_TUNABLEOP_ENABLED':'0','PYTORCH_TUNABLEOP_TUNING':'0'}
    env=dict(os.environ,**policy)
    tracked=subprocess.check_output(['git','ls-files','cross_module_gemm','full_step_graph','mlp_block_dispatch','qk_joint_rope','b4_bucket_cross_gemm'],cwd=ROOT,text=True).splitlines()
    sources={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in tracked
             if p.endswith(('.py','.cpp','.h','.hip')) and (ROOT/p).is_file()}
    # Include newly added entry files even before a local development commit.
    for p in ('b4_bucket_cross_gemm/solution.py','cross_module_gemm/core.py','tools/run_b4_bucket_cross_gemm.py'):
        sources[p]=hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
    write(out/'identity.json',dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),policy=policy,sources=sources,
        protocol=args.protocol,candidate=args.candidate,official_multi_graph_permission='UNCONFIRMED'))
    def launch(name,side,mode,load=None):
        print('START '+name,flush=True)
        cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker','--side',side,'--mode',mode,
             '--model-dir',str(Path(args.model_dir).resolve()),'--tokenizer',str(Path(args.tokenizer).resolve()),
             '--out',str(out/name),'--protocol',args.protocol,'--candidate',args.candidate]
        if load:cmd+=['--load',load]
        with (out/(name+'.log')).open('w') as log:
            result=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError('STOP: '+name+' failed; inspect its log')
        print('DONE '+name,flush=True)
        return json.loads((out/name/'records.json').read_text())
    if args.protocol=='regression':
        if args.candidate!='routed' or not args.token_evidence:
            raise ValueError('Regression requires routed candidate and explicit --token-evidence')
        prior=Path(args.token_evidence).resolve()
        old=json.loads((prior/'identity.json').read_text())
        if old.get('candidate')!='routed':raise ValueError('Wrong token evidence candidate')
        # Only this orchestration script changed. Model/operator source must match.
        for path,digest in old['sources'].items():
            if path=='tools/run_graph_kv_buckets.py':continue
            if path not in sources or sources[path]!=digest:
                raise RuntimeError('Cannot reuse tokens: source changed: '+path)
        a=json.loads((prior/'tokens-A/records.json').read_text())
        b=json.loads((prior/'tokens-B/records.json').read_text())
        if len(a)!=15 or len(b)!=15:raise ValueError('Incomplete prior routed token evidence')
        write(out/'reused-token-evidence.json',dict(folder=str(prior),commit=old['commit'],
            files_sha256={p:hashlib.sha256((prior/p).read_bytes()).hexdigest() for p in
                ('identity.json','tokens-A/records.json','tokens-B/records.json')},
            scope='Historical BW token evidence; current outputs still checked on every measured call'))
    else:
        a=launch('tokens-A','A','tokens');b=launch('tokens-B','B','tokens')
    if len(a)!=len(b):raise RuntimeError('Incomplete token gate')
    for index,(control,candidate) in enumerate(zip(a,b)):
        if (control['load'],control['phase'],control['token_ids'])!=(candidate['load'],candidate['phase'],candidate['token_ids']):
            raise RuntimeError('STOP: baseline/bucket full token mismatch')
        if control['phase']=='repeat_input':
            previous=b[index-2]
            if candidate['diagnostics']['kv_pointers']!=previous['diagnostics']['kv_pointers']:
                raise RuntimeError('STOP: same-shape KV allocation changed')
    write(out/'token-gate.json',dict(status='PASS',positions=sum(len(row)*len(row[0]) for row in [r['token_ids'] for r in b])))
    results=[]
    if args.protocol=='regression':loads=('load1_b1_l32_g256','load2_b8_l32_g256','load4_b4_l512_g64')
    else:loads=('load3_b4_l32_g512',) if args.protocol=='quick' else ('load3_b4_l32_g512','load1_b1_l32_g256','load2_b8_l32_g256','load4_b4_l512_g64')
    for load in loads:
        process=[]
        order=('A','B','B','A','B','A','A','B') if args.protocol=='formal' else ('A','B','B','A')
        for index,side in enumerate(order,1):
            rows=launch(load+'-%d-%s'%(index,side),side,'bench',load)
            measured=[r for r in rows if r['phase']=='measured']
            if len(measured)!=(5 if args.protocol=='formal' else 2):raise RuntimeError('Incomplete benchmark')
            process.append(dict(side=side,mean_s=statistics.mean(r['elapsed_s'] for r in measured),
                                peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in measured),
                                peak_reserved_bytes=max(r['peak_reserved_bytes'] for r in measured),
                                samples_s=[r['elapsed_s'] for r in measured]))
        if max(r['peak_allocated_bytes'] for r in process if r['side']=='B')>max(r['peak_allocated_bytes'] for r in process if r['side']=='A')+512*2**20:
            raise RuntimeError('STOP: bucket allocation overhead exceeds 512 MiB')
        if max(r['peak_reserved_bytes'] for r in process if r['side']=='B')>max(r['peak_reserved_bytes'] for r in process if r['side']=='A')+1024*2**20:
            raise RuntimeError('STOP: bucket reserved overhead exceeds 1 GiB')
        if args.protocol=='regression':
            control=[t for r in process if r['side']=='A' for t in r['samples_s']]
            candidate=[t for r in process if r['side']=='B' for t in r['samples_s']]
            clear_regression=min(candidate)>max(control)
            results.append(dict(load=load,processes=process,formal_pass=None,
                clear_regression=clear_regression,
                paired_change_percent=[100*(process[b]['mean_s']/process[a]['mean_s']-1) for a,b in ((0,1),(2,3))],
                interpretation='Positive change means slower. Lightweight data only; no formal non-regression claim.'))
            write(out/'performance.json',results)
            if clear_regression:
                write(out/'complete.json',dict(status='NO_GO_REGRESSION_SIGNAL',merge='NOT_DONE'))
                raise RuntimeError('STOP: all routed samples slower than all controls for '+load)
            continue
        if args.protocol=='formal':
            passed=all(process[b]['mean_s']<process[a]['mean_s'] for a,b in ((0,1),(3,2),(5,4),(6,7)))
            passed=passed and max(t for r in process if r['side']=='B' for t in r['samples_s'])<min(t for r in process if r['side']=='A' for t in r['samples_s'])
        else:
            passed=all(process[b]['mean_s']<process[a]['mean_s'] for a,b in ((0,1),(3,2)))
            passed=passed and max(t for r in process if r['side']=='B' for t in r['samples_s'])<min(t for r in process if r['side']=='A' for t in r['samples_s'])
        clear_regression = None
        if args.protocol=='formal' and load != 'load3_b4_l32_g512':
            control=[t for r in process if r['side']=='A' for t in r['samples_s']]
            candidate=[t for r in process if r['side']=='B' for t in r['samples_s']]
            clear_regression=(min(candidate)>max(control) and
                all(process[b]['mean_s']>process[a]['mean_s'] for a,b in ((0,1),(3,2),(5,4),(6,7))))
            # Untouched shapes are reviewed for regression; no speedup is required.
            passed=not clear_regression
        results.append(dict(load=load,processes=process,passed=passed,
                            clear_regression=clear_regression))
        write(out/'performance.json',results)
        if not passed:
            write(out/'complete.json',dict(status='NO_GAIN' if args.protocol=='quick' else 'NO_GO',protocol=args.protocol,
                reason='No full-generation positive signal' if args.protocol=='quick' else 'Frozen formal gate failed'))
            raise RuntimeError('STOP: full-generation screen failed for '+load)
    if any(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h for p,h in sources.items()):
        raise RuntimeError('Source changed during run')
    status='REGRESSION_DATA_READY_FOR_REVIEW' if args.protocol=='regression' else 'QUICK_POSITIVE_SIGNAL' if args.protocol=='quick' else 'PERFORMANCE_CANDIDATE'
    write(out/'complete.json',dict(status=status,
        adoption='BLOCKED_PENDING_OFFICIAL_MULTI_GRAPH_PERMISSION',merge='NOT_DONE',
        next_step='Manual review; no automatic formal benchmark'))


if __name__=='__main__':main()
