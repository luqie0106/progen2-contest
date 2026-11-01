#!/usr/bin/env python3
"""CPU-only checks; recording launchers never evaluate device arithmetic."""
import argparse
import ast
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tarfile
import tempfile
import types
from unittest.mock import patch


def load(name, path):
    spec=importlib.util.spec_from_file_location(name,path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True)
    args=parser.parse_args()
    repo=args.repo.resolve()
    here=Path(__file__).resolve().parent
    for path in here.glob('*.py'):ast.parse(path.read_text(),feature_version=(3,10))
    build=load('builder_fixture',here/'build_capture.py')
    original=(repo/'experiments/fp32_flash_attention/fp32_forward.py').read_text()
    captured=(here/'capture_forward.py').read_text()
    assert build.build(original)==captured
    original_node=build.original_function(original)
    capture_node=next(n for n in ast.parse(captured).body if isinstance(n,ast.FunctionDef) and n.name=='_prefill_capture')
    build.verify(original_node,capture_node)
    bad=ast.parse(captured)
    changed=next(n for n in ast.walk(bad) if isinstance(n,ast.Constant) and n.value=='ieee')
    changed.value='tf32'
    bad_node=next(n for n in bad.body if isinstance(n,ast.FunctionDef) and n.name=='_prefill_capture')
    try:build.verify(original_node,bad_node)
    except AssertionError:pass
    else:raise AssertionError('AST guard accepted changed dot precision')

    calls=[]
    class Jit:
        def __init__(self,function):self.function=function
        def __getitem__(self,grid):
            def call(*args,**kwargs):
                assert len(args)==self.function.__code__.co_argcount
                calls.append((self.function.__name__,grid,args,kwargs))
            return call
    class Tensor:
        shape=(1,16,32,96)
        def stride(self,index=None):
            value=(49152,96,1536,1)
            return value if index is None else value[index]
    fake_torch=types.ModuleType('torch')
    fake_triton=types.ModuleType('triton')
    fake_triton.jit=Jit
    fake_tl=types.ModuleType('triton.language')
    fake_tl.constexpr=object()
    fake_triton.language=fake_tl
    with patch.dict(sys.modules,{'torch':fake_torch,'triton':fake_triton,'triton.language':fake_tl}):
        kernel=load('capture_fixture',here/'capture_forward.py')
        q,k,v,output=Tensor(),Tensor(),Tensor(),Tensor()
        captures={n:object() for n in ('U','S','M','E','L','N','A')}
        kernel.launch_capture(q,k,v,output,captures,0.10206206890174671)
        name,grid,values,options=calls[-1]
        assert name=='_prefill_capture' and grid==(2,16) and len(values)==30
        assert values[:4]==(q,k,v,output) and values[-7:]==tuple(captures.values())
        assert options['enable_fp_fusion'] is False and options['num_warps']==4
        raw,scores=Tensor(),Tensor()
        raw.shape=scores.shape=(16,32)
        kernel.launch_tree(q,k,raw,scores,0.10206206890174671)
        assert calls[-1][0]=='_tree_qk' and len(calls[-1][2])==11
    assert 'torch' not in sys.modules and 'triton' not in sys.modules

    ir=load('ir_fixture',here/'ir_audit.py')
    cache=repo/'data/fp32-flash-attention/20261101T014445Z-correctness-t8v7b9hk/triton/POUKVm6i9MyP8mFJtA7zApL2-12jV50-AwiGeuo7vH8'
    ttir=(cache/'_prefill.ttir').read_text()
    llvm=(cache/'_prefill.llir').read_text()
    same=ir.audit(ttir,ttir,llvm,llvm)
    assert same['ttir_arithmetic_equal'] and same['llvm_arithmetic_signature_equal']
    renamed=re.sub(r'%([\w.]+)',r'%renamed_\1',ttir)
    assert ir.audit(ttir,'%extra = arith.constant 42 : i32\n'+renamed,llvm,llvm)['ttir_arithmetic_equal']
    assert not ir.audit(ttir,ttir.replace('0.102062069','0.112062069'),llvm,llvm)['ttir_arithmetic_equal']
    assert not ir.audit(ttir,ttir,llvm,llvm+'\n%x = fmul float %a, 1.0\n')['llvm_arithmetic_signature_equal']

    runner=load('runner_fixture',here/'run_diagnose.py')
    # Regression for a server checked out on an unrelated branch: no integrated
    # model files exist, but every resource predicate must still be enforced.
    legacy=load('legacy_probe_fixture',repo/'experiments/fp32_flash_attention/probe_layout.py')
    legacy_fn=next(n for n in ast.parse((repo/'experiments/fp32_flash_attention/probe_layout.py').read_text()).body
                   if isinstance(n,ast.FunctionDef) and n.name=='preflight')
    boundary=next(i for i,n in enumerate(legacy_fn.body) if isinstance(n,ast.Assign)
                  and isinstance(n.targets[0],ast.Name) and n.targets[0].id=='hashes')
    resource_fn=next(n for n in ast.parse((here/'resource_preflight.py').read_text()).body if isinstance(n,ast.FunctionDef))
    assert [ast.dump(n,include_attributes=False) for n in legacy_fn.body[:boundary]]==[
        ast.dump(n,include_attributes=False) for n in resource_fn.body]
    with tempfile.TemporaryDirectory(prefix='fp32-checkout-check-') as temp:
        empty_repo=Path(temp)/'repo'
        empty_repo.mkdir()
        for case in ('idle_missing_model','compute_busy','utilization','ownership_error'):
            out=Path(temp)/case
            out.mkdir()
            def probe(argv,cwd):
                stdout=''
                if argv[0]=='ps':
                    stdout='1 0 init\n'
                    if case=='compute_busy':stdout+='9000 1 python benchmark.py\n'
                elif argv[0]=='rocm-smi':
                    stdout='HCU Temp AvgPwr Perf PwrCap VRAM% HCU% Dec% Enc% Mode\n0 51C 231W auto 1000W 0% '+('10%' if case=='utilization' else '0%')+' 0% 0% Normal\n'
                return dict(argv=argv,returncode=0,stdout=stdout,stderr='')
            def handles():return dict(errors=['fixture unreadable'] if case=='ownership_error' else [],blockers=[])
            with patch.dict(sys.modules,{'probe_layout':legacy}), patch.object(legacy,'command',probe), \
                 patch.object(legacy,'scan_device_handles',handles):
                resource=load('resource_fixture',here/'resource_preflight.py')
                failed=False
                try:resource.preflight_resources(empty_repo,out)
                except RuntimeError:failed=True
                assert failed==(case!='idle_missing_model'),case
        assert not (empty_repo/'qkv_fp32_optimized').exists()
    with tempfile.TemporaryDirectory(prefix='fp32-diagnose-check-') as temp:
        out=Path(temp)
        fake_probe=types.ModuleType('resource_preflight')
        def busy(*args):raise RuntimeError('fixture: visible resource competitor')
        fake_probe.preflight_resources=busy
        with patch.dict(sys.modules,{'resource_preflight':fake_probe}), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            runner.worker(repo,repo/'data/fp32-flash-attention/20261101T014445Z-correctness-t8v7b9hk',out,
                          repo/'experiments/fp32_flash_attention')
        state=json.loads((out/'status.json').read_text())
        assert state['decision']=='PAUSE' and not state['diagnostic_complete']
        assert 'fixture' in state['reason']
    assert 'torch' not in sys.modules and 'triton' not in sys.modules
    # The actual supervisor is exercised with an inert child. No process is
    # started and all killpg calls are intercepted and checked for ownership.
    with tempfile.TemporaryDirectory(prefix='fp32-supervisor-check-') as temp:
        home=Path(temp).resolve()
        fake_repo=home/'repo'
        (fake_repo/'data/fp32-flash-attention').mkdir(parents=True)
        resolve=Path.resolve
        def fake_resolve(path,*args,**kwargs):
            return home if str(path)=='/public/home/xdzs2026_b0651' else resolve(path,*args,**kwargs)
        for mode in ('complete','failed','timeout','kill_required','unconfirmed'):
            kills=[]
            children=[]
            class Child:
                pid=987654321
                def __init__(self,argv,**kwargs):
                    self.out=Path(argv[argv.index('--out')+1])
                    self.waits=0
                    children.append(self)
                    assert kwargs['start_new_session'] is True
                def wait(self,timeout):
                    self.waits+=1
                    if mode in ('timeout','kill_required','unconfirmed'):
                        count={'timeout':1,'kill_required':2,'unconfirmed':3}[mode]
                        if self.waits<=count:raise subprocess.TimeoutExpired('fixture',timeout)
                        return -15
                    if mode=='failed':return 17
                    state=json.loads((self.out/'status.json').read_text())
                    state.update(diagnostic_complete=True,step='fixture_complete')
                    runner.write(self.out,'status.json',state)
                    return 0
            with patch.object(Path,'resolve',fake_resolve), patch.object(runner.subprocess,'Popen',Child), \
                 patch.object(runner.os,'killpg',lambda pid,sig:kills.append((pid,sig))), \
                 patch.object(sys,'argv',['runner','--repo',str(fake_repo)]), \
                 patch.dict(os.environ,dict(os.environ)), contextlib.redirect_stdout(io.StringIO()):
                runner.main()
            directory=children[0].out
            state=json.loads((directory/'status.json').read_text())
            assert state['diagnostic_complete']==(mode=='complete')
            if mode!='complete':assert state['decision']=='PAUSE'
            if mode in ('timeout','kill_required','unconfirmed'):
                assert kills[0]==(Child.pid,signal.SIGTERM)
                if mode!='timeout':assert kills[1]==(Child.pid,signal.SIGKILL)
                assert state['termination_confirmed']==(mode!='unconfirmed')
            else:assert kills==[]
            with tarfile.open(directory.with_suffix('.tar.gz')) as archive:
                assert any(name.endswith('/status.json') for name in archive.getnames())
                assert any(name.endswith('/artifact_manifest.json') for name in archive.getnames())
    print('PASS: Python3.10 grammar; store-only AST identity and precision-change rejection; '
          'real host launch argument/grid bindings; IR renaming and changed-arithmetic guards; '
          'resource failure stops before framework import; supervisor success/error/timeout/owned-group termination '
          'and partial archival fixtures; unchanged resource AST prefix; missing-live-model/competition/ownership regression. '
          'No GPU arithmetic or real process termination executed.')


if __name__=='__main__':main()
