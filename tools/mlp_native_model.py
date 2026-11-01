"""Full numerical gate and unchanged benchmark, recording outside timed regions."""
import argparse
import inspect
import json
from pathlib import Path
import runpy
import sys
from mlp_native_common import ROOT, compare, sha, verify_gate, write
sys.path.insert(0,str(ROOT))
import public_test as contest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--session',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--entry',choices=('qkv_fp32_optimized','mlp_native'),required=True)
    p.add_argument('--mode',choices=('numerical','bench'),required=True)
    args=p.parse_args();session=args.session.resolve();verify_gate(session)
    args.out.mkdir(exist_ok=False)
    contest.configure_runtime()
    import torch
    from mlp_native_environment import environment,require_runtime
    env=environment(torch)
    require_runtime(torch,env)
    initial=json.loads((session/'environment.json').read_text())
    for key in ('torch','hip','device','arch','precision','blas_preference','tunable','dtk_root','dtk_version_files'):
        if env[key]!=initial[key]:raise ValueError('Runtime differs: '+key)
    checks=[]; original_load=contest.load_solution; original_validate=contest.validate_outputs
    def load(*a,**kw):
        solution=original_load(*a,**kw)
        from qkv_combination_worker import identity
        observed=identity(solution,'qkv_fp32_optimized')
        source=Path(inspect.getsourcefile(type(solution.model.transformer)))
        reference=json.loads((session/'model-runtime.json').read_text())
        config=json.loads(json.dumps(solution.model.config.to_dict()))
        if sha(source)!=reference['model_source_sha256'] or config!=reference['model_config']:
            raise ValueError('Model source/config differs from capture')
        current_env=environment(torch)
        captured_env=json.loads((session/'environment-after.json').read_text())
        if current_env.get('loaded_libraries')!=captured_env.get('loaded_libraries'):
            raise ValueError('Loaded BLAS/HIP library identity differs from screen')
        observed.update(environment=current_env,model_source_sha256=sha(source),model_config=config)
        write(args.out/'runtime.json',observed)
        return solution
    def record(result,reference,load_id,iteration,time_s=None):
        diffs=[dict(sample=i,generation_step=j,actual=a,expected=b)
               for i,(x,y) in enumerate(zip(result,reference)) for j,(a,b) in enumerate(zip(x,y)) if a!=b]
        checks.append(dict(load=load_id,iteration=iteration,outputs=result,reference=reference,
                           same=sum(len(x) for x in reference)-len(diffs),
                           total=sum(len(x) for x in reference),time_s=time_s,
                           first_difference=diffs[0] if diffs else None))
        write(args.out/'outputs.json',checks)
        if diffs:raise RuntimeError('NUMERICAL_FAILURE: first zero-based sample/step/token saved')
    contest.load_solution=load
    if args.mode=='numerical':
        solution=load(ROOT/args.entry,ROOT/'progen2/checkpoints/progen2-medium',ROOT/'progen2/tokenizer.json','cuda:0')
        cases=json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
        from tokenizers import Tokenizer
        tokenizer=Tokenizer.from_file(str(ROOT/'progen2/tokenizer.json'))
        for case in cases:
            batch,length,tokens=[case[k] for k in ('batch_size','prefix_tokens','new_tokens')]
            contest.validate_prefixes(tokenizer,case['prefixes'],batch,length)
            reference=original_validate(case['reference_outputs'],batch,tokens)
            solution.reset(); result=solution.generate(case['prefixes'],tokens)
            result=original_validate(result,batch,tokens)
            record(result,reference,case['id'],1)
        return
    # Validate source-bound, complete numerical records for both entries first.
    for side in ('A','B'):
        rows=json.loads((session/f'numerical-{side}/outputs.json').read_text())
        if len(rows)!=4 or any(r['same']!=r['total'] for r in rows):
            raise ValueError('Incomplete numerical gate')
    def validate(value,batch,tokens):
        result=original_validate(value,batch,tokens)
        frame=inspect.currentframe().f_back
        if frame.f_code.co_filename==str(ROOT/'tools/benchmark_inference.py'):
            loc=frame.f_locals
            if loc.get('outputs') is value and 'elapsed' in loc:
                record(result,loc['reference'],loc['load_id'],loc['index']+1,loc['elapsed'])
        del frame
        return result
    contest.validate_outputs=validate
    argv=[str(ROOT/'tools/benchmark_inference.py'),'--submission',args.entry,'--warmup','3','--repeat','5',
          '--measurement-timestamps','--output-root',str(args.out/'raw')]
    write(args.out/'command.json',dict(argv=[sys.executable]+argv))
    sys.argv=argv;runpy.run_path(argv[0],run_name='__main__')
    if len(checks)!=20:raise ValueError('Incomplete measured outputs')


if __name__=='__main__':main()
