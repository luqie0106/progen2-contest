"""Gated full-token validation then independent-process ABBA bucket screening."""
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
    torch.manual_seed(1729);torch.cuda.manual_seed_all(1729)
    if args.side=='A':
        from full_step_graph.solution import Solution
    else:
        from graph_kv_bucketing.solution import Solution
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
            for _ in range(3):call(case,case['warmup_prefixes'],'warmup')
            for _ in range(5):call(case,case['prefixes'],'measured')
    write(folder/'complete.json',dict(status='PASS',side=args.side,mode=args.mode))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir',required=True)
    parser.add_argument('--tokenizer',required=True)
    parser.add_argument('--out',required=True)
    parser.add_argument('--worker',action='store_true',help=argparse.SUPPRESS)
    parser.add_argument('--mode',choices=('tokens','bench'),default='tokens')
    parser.add_argument('--side',choices=('A','B'))
    parser.add_argument('--load')
    args=parser.parse_args()
    if args.worker:return worker(args)
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=False)
    policy={'PYTORCH_TUNABLEOP_ENABLED':'0','PYTORCH_TUNABLEOP_TUNING':'0'}
    env=dict(os.environ,**policy)
    tracked=subprocess.check_output(['git','ls-files'],cwd=ROOT,text=True).splitlines()
    sources={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in tracked
             if p.endswith(('.py','.cpp','.h','.hip')) and (ROOT/p).is_file()}
    # Include newly added entry files even before a local development commit.
    for p in ('graph_kv_bucketing/solution.py','tools/run_graph_kv_buckets.py'):
        sources[p]=hashlib.sha256((ROOT/p).read_bytes()).hexdigest()
    write(out/'identity.json',dict(commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
        status=subprocess.check_output(['git','status','--short'],cwd=ROOT,text=True),policy=policy,sources=sources))
    def launch(name,side,mode,load=None):
        print('START '+name,flush=True)
        cmd=[sys.executable,'-u',str(Path(__file__).resolve()),'--worker','--side',side,'--mode',mode,
             '--model-dir',str(Path(args.model_dir).resolve()),'--tokenizer',str(Path(args.tokenizer).resolve()),
             '--out',str(out/name)]
        if load:cmd+=['--load',load]
        with (out/(name+'.log')).open('w') as log:
            result=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:raise RuntimeError('STOP: '+name+' failed; inspect its log')
        print('DONE '+name,flush=True)
        return json.loads((out/name/'records.json').read_text())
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
    for load in ('load3_b4_l32_g512','load1_b1_l32_g256','load2_b8_l32_g256','load4_b4_l512_g64'):
        process=[]
        for index,side in enumerate(('A','B','B','A','B','A','A','B'),1):
            rows=launch(load+'-%d-%s'%(index,side),side,'bench',load)
            measured=[r for r in rows if r['phase']=='measured']
            if len(measured)!=5:raise RuntimeError('Incomplete benchmark')
            process.append(dict(side=side,mean_s=statistics.mean(r['elapsed_s'] for r in measured),
                                peak_allocated_bytes=max(r['peak_allocated_bytes'] for r in measured),
                                peak_reserved_bytes=max(r['peak_reserved_bytes'] for r in measured),
                                samples_s=[r['elapsed_s'] for r in measured]))
        if max(r['peak_allocated_bytes'] for r in process if r['side']=='B')>max(r['peak_allocated_bytes'] for r in process if r['side']=='A')+512*2**20:
            raise RuntimeError('STOP: bucket allocation overhead exceeds 512 MiB')
        if max(r['peak_reserved_bytes'] for r in process if r['side']=='B')>max(r['peak_reserved_bytes'] for r in process if r['side']=='A')+1024*2**20:
            raise RuntimeError('STOP: bucket reserved overhead exceeds 1 GiB')
        passed=all(process[b]['mean_s']<process[a]['mean_s'] for a,b in ((0,1),(3,2),(5,4),(6,7)))
        # Require sample separation as the initial stability screen, keeping all outliers.
        passed=passed and max(t for r in process if r['side']=='B' for t in r['samples_s'])<min(t for r in process if r['side']=='A' for t in r['samples_s'])
        results.append(dict(load=load,processes=process,passed=passed))
        write(out/'performance.json',results)
        if not passed:raise RuntimeError('STOP: no stable full-generation benefit for '+load)
    if any(hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h for p,h in sources.items()):
        raise RuntimeError('Source changed during run')
    write(out/'complete.json',dict(status='PERFORMANCE_CANDIDATE',merge='NOT_DONE'))


if __name__=='__main__':main()
