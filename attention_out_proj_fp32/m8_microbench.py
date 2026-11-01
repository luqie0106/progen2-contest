"""M=8 only, after independently audited bitwise gate; no model installation."""
import argparse
import ctypes as C
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import MethodType

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--capture-run',type=Path,required=True)
    p.add_argument('--numerical-result',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=['timing','trace'],required=True)
    p.add_argument('--routing',choices=['direct','module'],default='direct')
    a=p.parse_args()
    a.output.mkdir(parents=True,exist_ok=False)
    gate=json.loads((ROOT/'attention_out_proj_fp32/evidence/IUOXOjWi/m8_gate_identity.json').read_text())
    if digest(a.numerical_result/'numerical.json')!=gate['numerical_json_sha256']:
        raise ValueError('Numerical gate identity mismatch')
    binary=a.numerical_result/'native_numerical.so'
    if digest(binary)!=gate['binary_sha256']:
        raise ValueError('Native binary differs from validated binary')
    for key in ('ROCBLAS_LAYER','PYTORCH_TUNABLEOP_ENABLED','PYTORCH_TUNABLEOP_TUNING'):
        if os.environ.get(key,'0').lower() not in ('','0','false'):
            raise RuntimeError('Logging/tuning active; timing identity differs')
    import public_test
    public_test.configure_runtime()
    import torch
    if not torch.cuda.is_available() or torch.version.hip is None:
        raise RuntimeError('Requires HIP/DCU')
    if torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision()!='highest':
        raise RuntimeError('Unexpected FP32 settings')
    # 0 is native GEMM_EX Default, a control rather than a new selected solution.
    active_indices=gate['candidates'] if a.routing=='direct' else [0,9325]
    if a.routing=='module' and 9325 not in gate['candidates']:
        raise ValueError('Selected index did not pass the audited M8 gate')
    result=dict(status='running',mode=a.mode,routing=a.routing,M=8,candidates=active_indices,raw=[],numerical=[],
                commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
                git_status=subprocess.check_output(['git','-C',str(ROOT),'status','--porcelain'],text=True).strip(),
                torch=torch.__version__,hip=torch.version.hip,tf32=False,precision='highest',
                binary_sha256=digest(binary),cpu_threads=torch.get_num_threads(),model_ab=False)
    def save():
        (a.output/'result.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    save()
    lib=C.CDLL(str(binary));handle=C.c_void_p()
    lib.outproj_inventory_create.argtypes=[C.c_void_p,C.POINTER(C.c_void_p)]
    lib.outproj_inventory_create.restype=C.c_int
    lib.outproj_inventory_destroy.argtypes=[C.c_void_p];lib.outproj_inventory_destroy.restype=C.c_int
    lib.outproj_numerical_call.argtypes=[C.c_void_p,C.c_int32,C.c_void_p,C.c_void_p,C.c_void_p,C.c_int32]
    lib.outproj_numerical_call.restype=C.c_int
    try:
        status=lib.outproj_inventory_create(C.c_void_p(torch.cuda.current_stream().cuda_stream),C.byref(handle))
        result['create_status']=status
        if status:raise RuntimeError('Native handle setup failed')
        start,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        start.record();end.record();end.synchronize()
        def measure(fn):
            torch.cuda.synchronize()
            start.record()
            t0=time.perf_counter_ns();y=fn();t1=time.perf_counter_ns()
            end.record();end.synchronize();t2=time.perf_counter_ns()
            values=dict(host_us=(t1-t0)/1000,wall_us=(t2-t0)/1000,event_us=start.elapsed_time(end)*1000)
            del y
            return values
        with torch.inference_mode():
            for sample in gate['samples']:
                file=a.capture_run/'timing'/sample['file']
                if digest(file)!=sample['sha256']:raise ValueError('Real tensor hash mismatch')
                payload=torch.load(file,map_location='cuda:0',weights_only=True)
                x,w=payload['input'],payload['weight']
                if x.numel()!=8*1536 or tuple(w.shape)!=(1536,1536) or x.dtype!=torch.float32 or w.dtype!=torch.float32 or payload['bias'] is not None:
                    raise ValueError('Expected bias-free FP32 M=8 tensor')
                def native_call(z,weight,index):
                    # Include output allocation and ctypes routing in host/wall intervals.
                    y=torch.empty_like(z)
                    status=lib.outproj_numerical_call(handle,8,C.c_void_p(weight.data_ptr()),C.c_void_p(z.data_ptr()),C.c_void_p(y.data_ptr()),index)
                    if status:raise RuntimeError(f'Native solution {index} failed: {status}')
                    return y
                if a.routing=='module':
                    def make_module():
                        module=torch.nn.Linear(1536,1536,bias=False,device='meta')
                        module.weight=torch.nn.Parameter(w,requires_grad=False)
                        return module.eval()
                    baseline_module=make_module()
                    native_modules={index:make_module() for index in active_indices}
                    for index,module in native_modules.items():
                        def routed(self,z,_index=index):
                            if (self.training or torch.is_grad_enabled() or self.bias is not None
                                    or tuple(z.shape)!=(8,1,1536) or z.dtype!=torch.float32
                                    or not z.is_contiguous() or z.device!=self.weight.device):
                                return torch.nn.functional.linear(z,self.weight,self.bias)
                            return native_call(z,self.weight,_index)
                        module.forward=MethodType(routed,module)
                    def default():return baseline_module(x)
                    def candidate(index):return native_modules[index](x)
                else:
                    def default():return torch.nn.functional.linear(x,w,None)
                    def candidate(index):return native_call(x,w,index)
                ref=default()
                for index in [None]+active_indices:
                    for repeat in range(3 if a.routing=='module' else 1):
                        y=default() if index is None else candidate(index)
                        exact=bool(torch.equal(y.view(torch.int32),ref.view(torch.int32)))
                        finite=bool(y.isfinite().all() & ref.isfinite().all())
                        result['numerical'].append(dict(key=sample['key'],index=index,repeat=repeat,finite=finite,bitwise=exact))
                        if not finite or not exact:
                            torch.save(dict(reference=ref,observed=y),a.output/'numerical_failure.pt')
                            raise RuntimeError('Fresh numerical gate failed; stop timing')
                if a.mode=='trace':
                    from torch.profiler import profile,ProfilerActivity,record_function
                    torch.cuda.synchronize()
                    with profile(activities=[ProfilerActivity.CPU,ProfilerActivity.CUDA],record_shapes=True,profile_memory=True) as prof:
                        for index in [None]+active_indices:
                            with record_function('M8::'+('aten_default' if index is None else str(index))):
                                y=default() if index is None else candidate(index)
                                del y
                        torch.cuda.synchronize()
                    prof.export_chrome_trace(str(a.output/f"layer_{sample['layer']}.json"))
                    save();continue
                for index in [None]+active_indices:
                    for _ in range(5):
                        y=default() if index is None else candidate(index)
                        del y
                for repeat in range(12):
                    # Control and rotated candidate order reduce fixed-position drift.
                    offset=repeat%len(active_indices)
                    indices=active_indices[offset:]+active_indices[:offset]
                    for index in [None]+indices:
                        order=['default','candidate'] if repeat%2==0 else ['candidate','default']
                        for arm in order:
                            fn=default if arm=='default' or index is None else lambda: candidate(index)
                            result['raw'].append(dict(key=sample['key'],repeat=repeat,index=index,arm=arm,**measure(fn)))
                save()
                del payload,x,w,ref
        result['status']='completed_micro_only'
    except BaseException as exc:
        result.update(status='failed',error=repr(exc));raise
    finally:
        if handle.value:result['destroy_status']=lib.outproj_inventory_destroy(handle)
        save()


if __name__=='__main__':main()
