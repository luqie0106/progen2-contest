#!/usr/bin/env python3
"""One isolated experiment: A/B local gates -> Tokens -> four-load screen -> formal ABBA."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
import traceback

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from decode_attention_common import BASE, BRANCH, PIN_PATH, POLICY, Stop, formal_decision, screen_decision, write
from run_storage import create_run_dir,set_run_permissions


def git(*args):
    return subprocess.check_output(['git','-C',str(ROOT),*args],text=True).strip()


def benchmark(folder):
    paths=list((folder/'benchmark').glob('*/result.json'))
    if len(paths)!=1:raise ValueError('Expected exactly this stage Benchmark result')
    result=json.loads(paths[0].read_text())
    if result['status']!='completed' or len(result['loads'])!=4:raise ValueError('Incomplete Benchmark')
    if any(not r['exact_match'] or r['same']!=r['total'] for load in result['loads'] for r in load['runs']):
        raise Stop('NUMERICAL_FAILURE','Benchmark Token mismatch')
    return {load['load_id']:[r['time_s'] for r in load['runs']] for load in result['loads']}


def identity():
    # One relevant-source snapshot, outside all device timers; never scan archived results.
    folders=('graph_decode_attention','cross_module_gemm','full_step_graph','mlp_block_dispatch',
             'mlp_native','qk_joint_rope','qkv_fp32_optimized','attention_rope_layout','rope_fp32_fused_mlp')
    names=[p for folder in folders for p in (ROOT/folder).glob('*') if p.suffix in ('.py','.cu','.cpp','.json')]
    names += [ROOT/'tools'/n for n in ('decode_attention_common.py','decode_attention_operator.py',
                'decode_attention_model.py','run_decode_attention.py','benchmark_inference.py')]
    names += [ROOT/'public_test.py',ROOT/'public_test_data/public_cases.json',
              ROOT/'progen2/models/progen/modeling_progen.py']
    return dict(commit=git('rev-parse','HEAD'),branch=git('branch','--show-current'),base=BASE,
                sources={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in names})


def main(args):
    out=create_run_dir(args.output_root.resolve(),ROOT)
    status=dict(decision='NOT_TESTED',stage='preflight',formal_abba='NOT_RUN',processes=[],policy=POLICY)
    env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',PYTORCH_TUNABLEOP_ENABLED='0',PYTORCH_TUNABLEOP_TUNING='0',
             PYTORCH_ROCM_ARCH='gfx936',PROGEN_DECODE_CACHE_ROOT=str(out/'cache'))
    for key,folder in [('TORCH_EXTENSIONS_DIR','extensions'),('TRITON_CACHE_DIR','triton'),
                       ('TMPDIR','tmp'),('TORCHINDUCTOR_CACHE_DIR','inductor')]:
        path=out/'cache'/folder;path.mkdir(parents=True);env[key]=str(path)
    # Pin only by explicit path and fixed accepted hash; no fallback to a rebuilt artifact.
    env['PROGEN_MLP_NATIVE_SO']=str(args.native_so.resolve())
    write(out/'review.json',status)
    def run(name,worker,extra):
        status['stage']=name;write(out/'review.json',status)
        path=out/name
        cmd=[sys.executable,'-u',str(ROOT/'tools'/worker),'--out',str(path)]+extra
        row=dict(stage=name,argv=cmd);status['processes'].append(row);write(out/'review.json',status)
        print('START',name,'LOG='+str(out/(name+'.log')),flush=True)
        with (out/(name+'.log')).open('x') as log:
            child=subprocess.run(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
        row['exit_code']=child.returncode;write(out/'review.json',status)
        if child.returncode:
            state=json.loads((path/'status.json').read_text()) if (path/'status.json').exists() else {}
            raise Stop(state.get('decision','NOT_TESTED'),name+': '+state.get('error','worker failed'))
        # A tracked mutation invalidates progression, without a second repository-wide hash scan.
        if git('rev-parse','HEAD')!=status['execution_sha'] or git('status','--porcelain','--untracked-files=no'):
            raise Stop('NOT_TESTED','Checkout changed during experiment')
        return path
    try:
        if git('branch','--show-current')!=BRANCH or git('status','--porcelain','--untracked-files=no'):
            raise ValueError('Require clean committed '+BRANCH)
        git('merge-base','--is-ancestor',BASE,'HEAD')
        changed=git('diff','--name-only',BASE,'HEAD').splitlines()
        if any(not n.startswith(('graph_decode_attention/','tools/decode_attention_',
                                  'tools/run_decode_attention','tools/check_decode_attention.',
                                  'tools/review_decode_attention.')) for n in changed):
            raise ValueError('Unexpected change outside independent experiment')
        run_identity=identity();status['execution_sha']=run_identity['commit'];write(out/'identity.json',run_identity)
        for name in run_identity['sources']:
            path=out/'source'/name;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes((ROOT/name).read_bytes())
        (out/'cases.json').write_bytes((ROOT/'public_test_data/public_cases.json').read_bytes())
        operator=run('operator','decode_attention_operator.py',[])
        status['operator']=json.loads((operator/'status.json').read_text())
        common=['--native-so',str(args.native_so.resolve())]
        control=run('tokens-A','decode_attention_model.py',['--side','A','--mode','tokens']+common)
        candidate=run('tokens-B','decode_attention_model.py',['--side','B','--mode','tokens','--control',str(control)]+common)
        status['tokens']='100% public four-load + lifecycle'
        # Actual loaded library identity, once per worker; no repeat checks inside timers.
        expected=json.loads((control/'runtime.json').read_text())
        def same_runtime(folder):
            actual=json.loads((folder/'runtime.json').read_text())
            for key in ('native_sha256','native_version','extension_sha256','tokenizer_sha256'):
                if actual[key]!=expected[key]:raise Stop('NOT_TESTED','Runtime library/tokenizer changed: '+key)
            if 'attention-runtime.json' in [p.name for p in folder.iterdir()]:
                if json.loads((folder/'attention-runtime.json').read_text())['sha256']!=json.loads((operator/'kernel-runtime.json').read_text())['sha256']:
                    raise Stop('NOT_TESTED','Loaded attention binary changed')
        same_runtime(candidate)
        values={}
        for side in ('A','B'):
            folder=run('screen-'+side,'decode_attention_model.py',['--side',side,'--mode','screen']+common)
            same_runtime(folder);values[side]=benchmark(folder)
        status['screen']=screen_decision(values['A'],values['B'])
        if not status['screen']['passed']:raise Stop('NO_GAIN','Four-load screen failed frozen thresholds')
        if args.stage=='screen':
            status.update(decision='NOT_TESTED',reason='Screen passed; formal ABBA explicitly deferred')
        else:
            legs={}
            for name in ('A1','B1','B2','A2'):
                folder=run(name,'decode_attention_model.py',['--side',name[0],'--mode','formal']+common)
                same_runtime(folder);legs[name]=benchmark(folder)
            status['formal_abba']=formal_decision(legs)
            status['decision']='PERFORMANCE_CANDIDATE' if status['formal_abba']['passed'] else 'NO_GAIN'
        status['stage']='complete'
    except BaseException as exc:
        status.update(decision=getattr(exc,'decision','NOT_TESTED'),error=str(exc),traceback=traceback.format_exc())
        traceback.print_exc()
    finally:
        write(out/'review.json',status)
        code=0 if status['stage']=='complete' else 1
        write(out/'exit.json',dict(exit_code=code))
        set_run_permissions(out)
        archive=Path(str(out)+'.tar')
        with tarfile.open(archive,'w') as tar:tar.add(out,arcname=out.name)
        archive.chmod(0o777);out.parent.chmod(0o777)
        print('EXACT_RUN='+str(out),flush=True)
        print('ARCHIVE='+str(archive),flush=True)
        print('DECISION='+status['decision'],flush=True)
    return code


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',type=Path,default=Path('/public/home/xdzs2026_b0651/results/graph-decode-attention'))
    p.add_argument('--native-so',type=Path,default=Path(PIN_PATH))
    p.add_argument('--stage',choices=('screen','all'),default='all',help='Default: proceed to formal ABBA only after every gate passes')
    args=p.parse_args();sys.exit(main(args))
