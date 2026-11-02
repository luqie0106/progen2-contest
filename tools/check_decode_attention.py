#!/usr/bin/env python3
"""Host-only regression checks: exact route delta, stop policy and failed-run packaging."""
import ast
import copy
import json
from pathlib import Path
import subprocess
import sys
import tarfile
import tempfile
import types
import contextlib
import io
import os
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from decode_attention_common import formal_decision,legacy_cases,screen_decision
import run_decode_attention as runner


def rejected(fn):
    try:fn()
    except ValueError:return
    raise AssertionError('Invalid evidence accepted')


def route():
    def step(path):
        tree=ast.parse(path.read_text())
        return next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='_step')
    control=step(ROOT/'full_step_graph/solution.py')
    class Delta(ast.NodeTransformer):
        counts=[0,0,0]
        def visit_Assign(self,node):
            if ast.unparse(node)=='qkv = block.attn.qkv_proj(x)':
                self.counts[0]+=1
                return ast.parse('qkv, mlp_input = self._joined_projection(layer, x)').body[0]
            return self.generic_visit(node)
        def visit_Call(self,node):
            if ast.unparse(node)=='block._mlp_decode(x)':
                self.counts[1]+=1
                return ast.parse('self._joined_tail(layer, mlp_input)',mode='eval').body
            if isinstance(node.func,ast.Attribute) and node.func.attr=='scaled_dot_product_attention':
                self.counts[2]+=1
                return ast.parse('self._attend(layer, q)',mode='eval').body
            return self.generic_visit(node)
    delta=Delta();expected=delta.visit(control)
    actual=step(ROOT/'graph_decode_attention/solution.py')
    assert delta.counts==[1,1,1]
    assert ast.dump(expected,include_attributes=False)==ast.dump(actual,include_attributes=False)
    # The existing control class still supplies prefill, generation, reset and capture.
    tree=ast.parse((ROOT/'graph_decode_attention/solution.py').read_text())
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef))
    assert {n.name for n in cls.body if isinstance(n,ast.FunctionDef)}=={'__init__','_attend','metadata','_step'}
    print('PASS: exact three-expression delta from full-step control (two already integrated, one new attention)')


def policy():
    assert len(legacy_cases())==125
    a={str(i):[1,1] for i in range(4)}
    b={str(i):[.97,.97] for i in range(4)}
    assert screen_decision(a,b)['passed']
    bad=copy.deepcopy(b);bad['0']=[1.011,1.011]
    assert not screen_decision(a,bad)['passed']
    assert not screen_decision(a,{k:[.99,.99] for k in a})['passed']
    rejected(lambda:screen_decision(a,{k:[.9] for k in a}))
    bad=copy.deepcopy(b);bad['0'][0]=float('nan');rejected(lambda:screen_decision(a,bad))
    legs={n:{str(i):[1 if n[0]=='A' else .97]*5 for i in range(4)} for n in ('A1','B1','B2','A2')}
    assert formal_decision(legs)['passed']
    bad=copy.deepcopy(legs);bad['B2']['0'][0]=1.01
    assert not formal_decision(bad)['passed'] # No dropping an inconvenient sample.
    bad=copy.deepcopy(legs);bad['A2']['0']=[.95]*5;bad['B2']['0']=[.951]*5
    assert not formal_decision(bad)['passed'] # Aggregate reduction alone cannot replace pair/separation checks.
    rejected(lambda:formal_decision({k:v for k,v in legs.items() if k!='A2'}))
    print('PASS: frozen screening/formal thresholds and incomplete/nonfinite evidence rejection')


def failure_archive():
    # Intentional preflight rejection, with no Torch import/device execution.
    with tempfile.TemporaryDirectory() as tmp:
        class Args:
            output_root=Path(tmp)/'results'
            native_so=Path('/does-not-exist')
            stage='all'
        def fake_git(*args):
            if args==('branch','--show-current'):return 'other-branch'
            raise AssertionError('Unexpected continued execution after failed preflight')
        with patch.object(runner,'git',fake_git),contextlib.redirect_stderr(io.StringIO()),contextlib.redirect_stdout(io.StringIO()):
            assert runner.main(Args)==1
        archives=list(Args.output_root.glob('*.tar'));assert len(archives)==1
        with tarfile.open(archives[0]) as archive:
            entries=archive.getmembers()
            assert all(x.mode==0o777 for x in entries)
            state=next(x for x in entries if x.name.endswith('/review.json'))
            assert json.load(archive.extractfile(state))['decision']=='NOT_TESTED'
            assert any(x.name.endswith('/exit.json') for x in entries)
        assert archives[0].stat().st_mode&0o777==0o777
    print('PASS: failed preflight stops before workers and packages logs/status with 777 modes')


def failed_worker():
    for decision in ('NUMERICAL_FAILURE','GRAPH_INCOMPATIBLE','NO_GAIN'):
        with tempfile.TemporaryDirectory() as tmp:
            args=types.SimpleNamespace(output_root=Path(tmp),native_so=Path('/none'),stage='all')
            calls=[]
            def fake_git(*argv):
                if argv==('branch','--show-current'):return runner.BRANCH
                if argv==('rev-parse','HEAD'):return 'execution-sha'
                return ''
            def child(command,**kwargs):
                if command[0]=='git':return types.SimpleNamespace(returncode=0,stdout=runner.BRANCH)
                calls.append(command)
                assert command[2].endswith('decode_attention_operator.py')
                folder=Path(command[command.index('--out')+1]);folder.mkdir()
                (folder/'status.json').write_text(json.dumps(dict(passed=False,decision=decision,error='intentional fixture')))
                return types.SimpleNamespace(returncode=1)
            ident=dict(commit='execution-sha',sources={})
            with patch.object(runner,'git',fake_git),patch.object(runner,'identity',lambda:ident), \
                 patch.object(runner.subprocess,'run',child),contextlib.redirect_stderr(io.StringIO()), \
                 contextlib.redirect_stdout(io.StringIO()):
                assert runner.main(args)==1
            assert len(calls)==1
            state=json.loads(next(Path(tmp).glob('*/review.json')).read_text())
            assert state['decision']==decision and state['formal_abba']=='NOT_RUN'
    print('PASS: numerical/Graph/no-gain failures stop before model/Benchmark workers, without retries')


def run_cache():
    from decode_attention_common import bind_run_cache
    with tempfile.TemporaryDirectory() as tmp:
        fake=types.ModuleType('public_test');calls=[]
        def original():
            calls.append(1);os.environ['TORCH_EXTENSIONS_DIR']='/wrong/shared-cache'
        fake.configure_runtime=original
        before=sys.pycache_prefix
        try:
            with patch.dict(sys.modules,{'public_test':fake}),patch.dict(os.environ,{'PROGEN_DECODE_CACHE_ROOT':tmp}):
                bind_run_cache(Path(tmp)/'operator')
                fake.configure_runtime();fake.configure_runtime() # The Benchmark calls it again.
                assert len(calls)==2
                assert os.environ['TORCH_EXTENSIONS_DIR']==str(Path(tmp)/'extensions')
                assert Path(os.environ['TMPDIR']).is_dir()
        finally:sys.pycache_prefix=before
    print('PASS: repeated original runtime setup keeps compilation/artifacts in this session cache')


if __name__=='__main__':route();policy();failure_archive();failed_worker();run_cache()
