"""Fixed-count default F.linear repeatability diagnostic; no candidate/tuning/timing."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

from fc_out_solution_check import compare_values, make_synthetic_inputs


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--control-run',type=Path,required=True)
    parser.add_argument('--repeats',type=int,default=8)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if not 2<=args.repeats<=8:raise SystemExit('Use a fixed count from 2 to 8; no adaptive retries')
    if args.out.exists():raise SystemExit('Output directory must be new')
    args.out.mkdir(parents=True)
    r=dict(purpose='default repeatability characterization only; not acceptance',requested_repeats=args.repeats,
           candidate_executed=False,precision_policy_changed=False,tuning=False,performance_measured=False,
           full_model_tested=False,comparisons=[],git_head=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip(),
           script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    outputs={};torch=None;exit_code=1
    try:
        prior_path=args.control_run/'check/result.json';prior=json.loads(prior_path.read_text())
        if prior.get('error')!='Reference is not bitwise stable; candidate not executed':
            raise ValueError('Require the exact prior reference-instability evidence')
        r['control_evidence_sha256']=hashlib.sha256(prior_path.read_bytes()).hexdigest()
        if os.environ.get('PYTORCH_TUNABLEOP_TUNING')!='0' or os.environ.get('PYTORCH_TUNABLEOP_ENABLED')=='1':
            raise ValueError('Require disabled search and no enabled Tunable override')
        for name in ('ROCBLAS_TENSILE_GEMM_OVERRIDE_PATH','TORCH_BLAS_PREFER_CUBLASLT','DISABLE_ADDMM_CUDA_LT','DISABLE_ADDMM_HIP_LT'):
            if name in os.environ:raise ValueError('Refuse path/algorithm variable: '+name)
        import torch as module
        torch=module
        import torch.cuda.tunable as tunable
        if tunable.is_enabled() or tunable.tuning_is_enabled():raise ValueError('Require Tunable/search disabled')
        if torch.backends.cuda.matmul.allow_tf32 or torch.get_float32_matmul_precision()!='highest':
            raise ValueError('Precision policy differs; no flags changed')
        if not str(torch.backends.cuda.preferred_blas_library()).endswith('.Cublas'):
            raise ValueError('Require original BLAS preference')
        if torch.__version__!=prior['torch'] or getattr(torch.version,'git_version',None)!=prior['torch_git'] or torch.version.hip!=prior['hip']:
            raise ValueError('Torch/HIP differs from the recorded control run')
        props=torch.cuda.get_device_properties(0)
        if 'gfx936' not in getattr(props,'gcnArchName',''):raise ValueError('Require gfx936')
        r.update(torch=torch.__version__,torch_git=torch.version.git_version,hip=torch.version.hip,device=str(props),
                 seed=prior['seed'],inputs='same synthetic generator and scaling as control probe; not checkpoint weights')
        x,weight,bias=make_synthetic_inputs(torch,r['seed'])
        r['input_addresses']=dict(x=hex(x.data_ptr()),weight=hex(weight.data_ptr()),bias=hex(bias.data_ptr()))
        reference=None;previous=None;addresses=[]
        with torch.inference_mode():
            for index in range(args.repeats):
                y=torch.nn.functional.linear(x,weight,bias)
                addresses.append(hex(y.data_ptr()))
                cpu=y.detach().cpu().contiguous()
                del y  # Release before the next call; logs verify actual reuse, no forced allocator changes.
                outputs['reference_'+str(index)]=cpu
                current=(cpu.reshape(-1).tolist(),cpu.view(torch.int32).reshape(-1).tolist())
                if reference is None:reference=current
                first=compare_values(*reference,*current)
                adjacent=compare_values(*(previous if previous is not None else reference),*current)
                r['comparisons'].append(dict(repeat_index=index,against_first=first,against_previous=adjacent))
                if not first['finite']:raise ValueError('Nonfinite default output; stop')
                previous=current
        r['completed_repeats']=len(outputs)
        r['output_addresses']=addresses
        r['same_output_address']=len(set(addresses))==1
        r['bitwise_stable_against_first']=all(v['against_first']['bitwise_equal'] for v in r['comparisons'])
        r['largest_observed_abs_difference_against_first']=max(v['against_first']['max_abs_error'] for v in r['comparisons'])
        r['largest_observed_abs_difference_adjacent']=max(v['against_previous']['max_abs_error'] for v in r['comparisons'])
        r['interpretation']='Finite fixed-count characterization may complete with bitwise_stable=False; no candidate is accepted and no tolerance is inferred. Eight samples do not establish an error bound or root cause.'
        exit_code=0
    except Exception as error:r['error']=str(error)
    finally:
        if outputs and torch is not None:torch.save(outputs,args.out/'outputs.pt')
        r['diagnostic_exit_code']=exit_code
        (args.out/'result.json').write_text(json.dumps(r,indent=2)+'\n')
    print(json.dumps(dict(output=str(args.out),exit_code=exit_code,bitwise_stable=r.get('bitwise_stable_against_first'),error=r.get('error')),indent=2))
    raise SystemExit(exit_code)


if __name__=='__main__':
    main()
