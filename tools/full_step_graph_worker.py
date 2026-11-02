#!/usr/bin/env python3
"""Fresh hardware worker; observers and evidence writes stay outside timed generate."""
import argparse
import inspect
from pathlib import Path
import runpy
import sys
import traceback

from mlp_native_common import ROOT,sha,write
from mlp_integration_abccba import read
from full_step_graph_common import CONFIG,ENTRIES,lifecycle,check_progress
from mlp_dispatch_tokens_common import compare_tokens,validate_cases
sys.path.insert(0,str(ROOT))


def installed_metadata(solution,side):
    # public_test loads A's solution.py under contest_solution_<hash>. That
    # Solution is distinct from mlp_block_dispatch.solution.Solution, even
    # though the file is identical; zero-argument super() binds to its own class.
    if side=='A':return solution.metadata
    from mlp_block_dispatch.solution import Solution as CurrentCombination
    return CurrentCombination.metadata.fget(solution)


def run(out,side,mode):
    import public_test as contest
    contest.configure_runtime()
    import torch
    from mlp_native_environment import environment,require_runtime
    from mlp_dispatch_token_worker import seed
    seed(torch)
    before=environment(torch);write(out/'environment-before.json',before);require_runtime(torch,before)
    if not str(before['arch']).startswith('gfx936'):raise ValueError('Frozen native plans require gfx936')
    cases=read(out.parent,'cases.json')['loads'];validate_cases(cases)
    original_load,original_validate=contest.load_solution,contest.validate_outputs
    holder={};records=[]

    def load(*args,**kwargs):
        solution=original_load(*args,**kwargs);holder['solution']=solution
        from qk_joint_rope_worker import identity as optimized_identity
        from types import SimpleNamespace
        from mlp_native.runtime import load_native
        native=load_native()
        if any(not hasattr(b,'_mlp_decode') for b in solution.model.transformer.h):
            raise ValueError('Missing current native MLP installation')
        plans=[]
        for layer,b in enumerate(solution.model.transformer.h):
            cells=dict(zip(b._mlp_decode.__code__.co_freevars,(c.cell_contents for c in b._mlp_decode.__closure__)))
            for role in ('fc_in','fc_out'):
                method=cells[role]
                if method.__name__!='forward' or type(method.__self__).__name__!='LinearPlan':
                    raise ValueError('Wrong native callable')
                plans.append(dict(layer=layer,role=role,callable='LinearPlan.forward'))
        source=Path(inspect.getsourcefile(type(solution.model.transformer)))
        if sha(source)!=sha(ROOT/'progen2/models/progen/modeling_progen.py'):
            raise ValueError('Unexpected actual model source')
        # Existing checker describes installed modules; direct decode is audited
        # separately through actual class/mode/device progression, never mislabeled.
        installed=SimpleNamespace(model=solution.model,rope_tables=solution.rope_tables,
                                  device=solution.device,metadata=installed_metadata(solution,side))
        runtime=dict(entry=ENTRIES[side],installed_model=optimized_identity(installed,'qk_joint_rope'),
                     native=dict(path=native.library(),sha256=sha(native.library()),version=native.version()),
                     plans=plans,metadata=solution.metadata,
                     model_config=solution.model.config.to_dict(),model_source_sha256=sha(source),
                     tokenizer_sha256=sha(solution.tokenizer_path),
                     assets={str(p.relative_to(solution.model_dir)):sha(p) for p in sorted(solution.model_dir.glob('*'))
                             if p.is_file() and p.suffix in ('.json','.bin','.safetensors')})
        if side!='A' and solution.decode_mode!=('graph' if side=='C' else 'eager'):
            raise ValueError('Wrong full-step mode')
        write(out/'runtime.json',runtime)
        return solution

    def diagnostic():
        return holder['solution'].diagnostics() if side!='A' else None

    def validate(value,batch,tokens):
        value=original_validate(value,batch,tokens)
        if mode=='bench':
            i=len(records);case=cases[i//9];slot=i%9
            phase='reference' if slot==0 else 'warmup' if slot<=3 else 'measured'
            row=dict(load=case['id'],phase=phase,outputs=value)
            if phase!='reference':
                row['diagnostics']=diagnostic()
                check_progress(row['diagnostics'],side,case['batch_size'],case['prefix_tokens'],case['new_tokens'])
            if phase=='measured':row['comparison']=compare_tokens(case,value,case['reference_outputs'])
            records.append(row);write(out/'outputs.json',records)
            if phase=='measured' and row['comparison']['same']!=row['comparison']['total']:
                raise ValueError('NUMERICAL_FAILURE: benchmark output differs')
        return value

    contest.load_solution,contest.validate_outputs=load,validate
    try:
        if mode=='tokens':
            solution=load(ROOT/ENTRIES[side],ROOT/'progen2/checkpoints/progen2-medium',ROOT/'progen2/tokenizer.json','cuda:0')
            if side=='C':
                from full_step_graph_kernel_check import check
                write(out/'kernel-check.json',check(solution,out));seed(torch)
            for case in cases:
                print('FULL_TOKENS',side,case['id'],flush=True)
                solution.reset()
                value=original_validate(solution.generate(case['prefixes'],case['new_tokens']),case['batch_size'],case['new_tokens'])
                diag=diagnostic();check_progress(diag,side,case['batch_size'],case['prefix_tokens'],case['new_tokens'])
                row=dict(load=case['id'],outputs=value,diagnostics=diag,
                         comparison=compare_tokens(case,value,case['reference_outputs']))
                if side!='A':
                    if not bool(torch.isfinite(solution._last_logits).all()):raise ValueError('NUMERICAL_FAILURE: nonfinite logits')
                    row['last_logits']=solution._last_logits.detach().cpu().tolist()
                records.append(row);write(out/'outputs.json',records)
                if row['comparison']['same']!=row['comparison']['total']:
                    raise ValueError('NUMERICAL_FAILURE: full output differs')
            requests=lifecycle(cases);extra=[]
            for index,request in enumerate(requests):
                # Deliberately no caller reset between lifecycle requests.
                value=original_validate(solution.generate(request['prefixes'],request['tokens']),request['batch'],request['tokens'])
                diag=diagnostic();check_progress(diag,side,request['batch'],request['length'],request['tokens'])
                row=dict(request=request,outputs=value,diagnostics=diag)
                extra.append(row);write(out/'lifecycle.json',extra)
                if side!='A' and value!=read(out.parent/'tokens-A','lifecycle.json')[index]['outputs']:
                    raise ValueError('NUMERICAL_FAILURE: lifecycle differs from current control')
            if extra[0]['outputs']!=extra[2]['outputs'] or extra[0]['outputs']!=extra[4]['outputs']:
                raise ValueError('NUMERICAL_FAILURE: A/B/A state leak')
        else:
            sys.argv=['benchmark_inference.py','--submission',ENTRIES[side],'--device','cuda:0',
                      '--warmup','3','--repeat','5','--measurement-timestamps','--output-root',str(out/'raw')]
            runpy.run_path(str(ROOT/'tools/benchmark_inference.py'),run_name='__main__')
            if len(records)!=36:raise ValueError('Incomplete benchmark records')
    finally:
        contest.load_solution,contest.validate_outputs=original_load,original_validate
        write(out/'environment-after.json',environment(torch))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--side',choices=ENTRIES,required=True)
    p.add_argument('--mode',choices=('tokens','bench'),required=True);args=p.parse_args()
    args.out.mkdir(exist_ok=False)
    try:run(args.out,args.side,args.mode)
    except Exception as exc:
        write(args.out/'failure.json',dict(error=str(exc),traceback=traceback.format_exc()))
        traceback.print_exc();sys.exit(1)
