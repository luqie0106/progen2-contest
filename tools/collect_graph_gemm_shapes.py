#!/usr/bin/env python3
"""Bounded shape/capture evidence probe. Never a performance benchmark."""
import argparse,json,os,pathlib,subprocess,sys
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'tools'))
def main(a):
 from mlp_native_common import write
 from cross_module_gemm_worker import runtime
 from decode_profile_current import reuse_native
 a.out.mkdir(parents=True,exist_ok=False)
 changed=subprocess.check_output(['git','diff','ceef0bc3','--name-only','--','graph_dataflow_fusion','cross_module_gemm','full_step_graph','mlp_native'],cwd=ROOT,text=True)
 if changed.strip():raise ValueError('Frozen computation source differs')
 if os.environ.get('ROCBLAS_LAYER')!='1' or not os.environ.get('ROCBLAS_LOG_TRACE_PATH'):raise ValueError('Set rocBLAS trace environment before starting process')
 torch,_,env=runtime(a.out, allow_rocblas_trace=True);reuse_native(a.out)
 from graph_dataflow_fusion.solution import Solution
 s=Solution(ROOT/'progen2/checkpoints/progen2-medium',ROOT/'progen2/tokenizer.json','cuda:0')
 capacity={1:288,4:544}[a.batch]
 write(a.out/'identity.json',dict(sha=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),frozen='ceef0bc3',batch=a.batch,capacity=capacity,entry='graph_dataflow_fusion/solution.py',purpose='dummy capture evidence only; no latency or token correctness claim'))
 with torch.inference_mode(),torch.cuda.device(s.device):
  s._allocate(a.batch,capacity)
  # Precompile exactly the same step without changing its dispatch or expressions.
  with s._math():
   for _ in range(3):s._clear();s._step()
  torch.cuda.synchronize(s.device);s._clear()
  with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=True) as p:
   s._capture() # original three warm steps, actual capture, and clear
   s._graph.replay()
   torch.cuda.synchronize(s.device)
  p.export_chrome_trace(str(a.out/'capture-and-one-replay.trace.json'))
 write(a.out/'status.json',dict(status='collected_not_attributed',note='Trace includes warmup, capture and one replay. Capture-host correlations may be absent. Never transfer eager IDs to replay. Node identity proof remains required.'))
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--batch',type=int,choices=[1,4],required=True);p.add_argument('--out',type=pathlib.Path,required=True);main(p.parse_args())
