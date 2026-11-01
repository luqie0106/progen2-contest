#!/usr/bin/env python3
"""Fixed four-shape HIP microbench; raw ABBA samples, not model performance."""
import argparse
import json
from pathlib import Path
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();args.output.mkdir(parents=True,exist_ok=False)
    import torch
    from attention_rope_layout.core import FullHeadTables
    from qk_joint_rope.core import apply_joint
    assert torch.version.hip and torch.cuda.is_available(),'Real HIP required'
    torch.manual_seed(20261101)
    rows=[]
    def save(status):
        (args.output/'samples.json').write_text(json.dumps(dict(status=status,samples=rows,
            scope='GPU event span includes host supply gaps; not pure kernel duration; no parameter search'),indent=2)+'\n')
    save('running')
    with torch.inference_mode():
        for b,s,off in [(1,32,0),(8,32,0),(1,1,159),(8,1,159)]:
            packed=torch.randn(b,s,4608,device='cuda:0')
            q,v,k=[t.view(b,s,16,96)for t in packed.split(1536,-1)]
            tables=FullHeadTables([(48,'cuda:0')],1024)
            pair=tables.fixed_pos_embedding(q[...,:48],seq_len=s+off)
            def call(which):
                if which=='A':
                    out_k=tables.apply_full_head(k,pair,off)
                    return tables.apply_full_head(q,pair,off),out_k
                return apply_joint(q,k,pair,off)
            for _ in range(10):call('A');call('B')
            torch.cuda.synchronize()
            for block,which in enumerate('ABBA'):
                for sample in range(25):
                    torch.cuda.synchronize()
                    start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    start.record();cpu=time.process_time_ns();wall=time.perf_counter_ns()
                    outputs=call(which)
                    enqueue=time.perf_counter_ns()-wall;cpu=time.process_time_ns()-cpu
                    end.record();end.synchronize();complete=time.perf_counter_ns()-wall
                    rows.append(dict(batch=b,sequence=s,offset=off,block=block,variant=which,sample=sample,
                                     host_enqueue_us=enqueue/1000,process_cpu_us=cpu/1000,
                                     completion_wall_us=complete/1000,event_span_us=start.elapsed_time(end)*1000))
                save('running')
    save('completed')


if __name__=='__main__':main()
