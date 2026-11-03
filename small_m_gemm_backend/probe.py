#!/usr/bin/env python3
"""One hipBLASLt heuristic versus the integrated joined linear; real HIP only."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools'), str(ROOT/'progen2')]
import torch
from bench_joined_gemm_inductor import load_control, compile_options, kernel_names
from mlp_native_common import sha
from mlp_native_environment import environment, require_runtime


def load_lt(out):
    from torch.utils.cpp_extension import load, ROCM_HOME
    root = Path(os.environ.get('MLP_NATIVE_DTK_ROOT') or ROCM_HOME or '/opt/rocm').resolve()
    source = ROOT/'small_m_gemm_backend/hipblaslt.cpp'
    name = 'progen_joined_lt_' + hashlib.sha256(source.read_bytes()).hexdigest()[:12]
    build = out/'build'
    build.mkdir()
    staged = build/'hipblaslt.cpp'
    staged.write_bytes(source.read_bytes())
    lib = load(name=name, sources=[str(staged)], build_directory=str(build), with_cuda=True,
               extra_cflags=['-O3', '-std=c++17', '-fno-fast-math', '-D__HIP_PLATFORM_AMD__=1',
                             '-DUSE_ROCM=1', '-I'+str(root/'include')],
               extra_ldflags=['-L'+str(root/'lib'), '-Wl,-rpath,'+str(root/'lib'), '-lhipblaslt'],
               verbose=True)
    return lib


def capture(fn):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = fn()
    graph.replay()
    torch.cuda.synchronize()
    return output, graph


def replay_samples(graph, count=100):
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(10): graph.replay()
    torch.cuda.synchronize()
    start.record()
    for _ in range(count): graph.replay()
    end.record()
    end.synchronize()
    return start.elapsed_time(end)*1000/count


def stats(a, b):
    delta=(a-b).abs()
    return {'max_abs': float(delta.max()), 'max_rel': float((delta / a.abs().clamp_min(1e-30)).max()),
            'allclose_rtol_1e-4_atol_1e-5': bool(torch.allclose(a,b,rtol=1e-4,atol=1e-5)),
            'finite': bool(torch.isfinite(b).all())}


def run(out, result):
    torch.manual_seed(0)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    env = environment(torch)
    result['environment'] = env
    require_runtime(torch, env)
    if not str(env['arch']).startswith('gfx936'): raise RuntimeError('Requires gfx936')
    native = load_lt(out)
    result['native_extension'] = {'path': native.__file__, 'sha256': sha(native.__file__)}
    control = load_control()
    weight, bias = control._joined_weights[0], control._joined_biases[0]
    options, _ = compile_options()
    compiled = torch.compile(torch.nn.functional.linear, fullgraph=True, dynamic=False, options=options)
    out_proj = control.blocks[0].attn.out_proj
    observed = {}
    hook = out_proj.register_forward_pre_hook(lambda module, inputs: observed.update(x=inputs[0].detach().clone()))
    for m in (1,4,8):
        row = result['cases'].setdefault(str(m), {})
        control.generate(['ACDEFGHIKLMNPQRSTVWYACDEFGHIKLMNPQR']*m, 2)
        x=control.captured_input
        if tuple(x.shape)!=(m,1,1536) or not x.is_contiguous(): raise RuntimeError('Unexpected input layout')
        row['input']={'shape':list(x.shape),'stride':list(x.stride())}
        row['out_proj_kernels']=kernel_names(out_proj,(observed['x'],),torch)
        if not row['out_proj_kernels']: raise RuntimeError('No out_proj device activities observed')
        # Same complete projection: GEMM with no bias, then the existing sliced bias add.
        def joined(fn):
            y=fn(x)
            return y[..., :4608], y[..., 4608:]+bias
        baseline=lambda: joined(lambda z: compiled(z,weight))
        baseline()  # Integrated options and selected backend are warmed before capture.
        torch.cuda.synchronize()
        row['baseline_kernels']=kernel_names(baseline,(),torch)
        if not row['baseline_kernels']: raise RuntimeError('No baseline device activities observed')
        try:
            plan=native.Plan(weight,m)
        except RuntimeError as exc:
            if 'no usable hipBLASLt heuristic' in str(exc):
                row['failure']=str(exc); result['status']='UNSUPPORTED'; return
            raise
        row['workspace_bytes']=plan.workspace_size
        candidate=lambda: joined(plan.forward)
        a=baseline(); b=candidate(); torch.cuda.synchronize()
        if any(u.shape != v.shape or u.stride() != v.stride() or u.dtype != v.dtype for u,v in zip(a,b)):
            raise RuntimeError('Candidate output layout differs from integrated projection')
        row['numerical']=[stats(u,v) for u,v in zip(a,b)]
        row['output']=[{'shape':list(v.shape),'stride':list(v.stride()),'dtype':str(v.dtype)} for v in b]
        if any(not q['finite'] or not q['allclose_rtol_1e-4_atol_1e-5'] for q in row['numerical']):
            row['status']='NUMERICAL_FAIL'; result['status']='NO_GAIN'; return
        row['candidate_kernels']=kernel_names(candidate,(),torch)
        if not row['candidate_kernels']: raise RuntimeError('No candidate device activities observed')
        result['environment_after_load']=environment(torch)
        # Same capture function for both; raw samples are per-replay device time.
        graph_a, ga=capture(baseline)
        graph_b, gb=capture(candidate)
        graph_diff=[stats(u,v) for u,v in zip(graph_a,graph_b)]
        row['graph_numerical']=graph_diff
        if any(not q['finite'] or not q['allclose_rtol_1e-4_atol_1e-5'] for q in graph_diff):
            row['status']='GRAPH_NUMERICAL_FAIL'; result['status']='NO_GAIN'; return
        row['graph']='PASS'
        a_samples=[]; b_samples=[]
        for i in range(6):
            for graph, samples in (((ga,a_samples),(gb,b_samples)) if i%2==0 else ((gb,b_samples),(ga,a_samples))):
                samples.append(replay_samples(graph))
        row['baseline_us']=a_samples; row['candidate_us']=b_samples
        row['reduction_percent']=[100*(a-b)/a for a,b in zip(a_samples,b_samples)]
        row['median_reduction_percent']=100*(statistics.median(a_samples)-statistics.median(b_samples))/statistics.median(a_samples)
        row['status']='PASS'
        (out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    hook.remove()
    result['status']='POSITIVE_LOCAL' if any(min(r['reduction_percent'])>=10 for r in result['cases'].values()) else 'NO_GAIN'


def main():
    parser=argparse.ArgumentParser(); parser.add_argument('--out',type=Path,required=True); args=parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=True)
    result={'status':'PENDING_DCU','cases':{},'base':'73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2',
            'execution_sha':subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip(),
            'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in (ROOT/'small_m_gemm_backend/probe.py',ROOT/'small_m_gemm_backend/hipblaslt.cpp',ROOT/'joined_gemm_inductor/solution.py',ROOT/'tools/bench_joined_gemm_inductor.py')},
            'scope':'local operator screen; no Token acceptance or full model performance'}
    try:
        with torch.inference_mode(): run(args.out,result)
    except Exception:
        result['status']='INCOMPLETE'
        result['failure']=traceback.format_exc()
        print(result['failure'],flush=True)
    finally:
        (args.out/'result.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
        print('status:',result['status'],flush=True)
    return 0 if result['status'] in ('POSITIVE_LOCAL','NO_GAIN','UNSUPPORTED') else 1

if __name__=='__main__': sys.exit(main())
