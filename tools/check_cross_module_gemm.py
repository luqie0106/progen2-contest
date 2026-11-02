#!/usr/bin/env python3
"""Static drift/AST checks; optional real CPU tensors, never DCU acceptance."""
import argparse
import ast
import copy
from pathlib import Path
import sys
import json
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cross_module_gemm.core import joined_step, project


def static():
    source = ROOT/'full_step_graph/solution.py'
    tree = ast.parse(source.read_text())
    original = next(n for n in tree.body if isinstance(n, ast.ClassDef)).body
    step = next(n for n in original if isinstance(n, ast.FunctionDef) and n.name == '_step')
    # Compile under the actual source filename so inspect/hash guards see the real control.
    namespace = {}
    exec(compile(ast.Module(body=[step], type_ignores=[]), str(source), 'exec'), namespace)
    transformed = joined_step(namespace['_step'])
    assert '_joined_projection' in transformed.__code__.co_names
    # The tail lives within the loop bytecode on all supported Python versions.
    calls = [n for n in ast.walk(step) if isinstance(n, ast.Call)]
    assert sum(ast.unparse(n) == 'block._mlp_decode(x)' for n in calls) == 1
    # Independently assert which statements the candidate is allowed to change.
    class Expected(ast.NodeTransformer):
        def visit_Assign(self, n):
            if ast.unparse(n) == 'qkv = block.attn.qkv_proj(x)':
                return ast.parse('qkv, mlp_input = self._joined_projection(layer, x)').body[0]
            return self.generic_visit(n)
        def visit_Call(self, n):
            if ast.unparse(n) == 'block._mlp_decode(x)':
                return ast.parse('self._joined_tail(layer, mlp_input)', mode='eval').body
            return self.generic_visit(n)
    expected = ast.fix_missing_locations(Expected().visit(copy.deepcopy(step)))
    expected_ns = {}; exec(compile(ast.Module(body=[expected], type_ignores=[]), '<expected>', 'exec'), expected_ns)
    assert transformed.__code__.co_code == expected_ns['_step'].__code__.co_code
    class Drift:
        def _step(self):
            return 0
    try:
        joined_step(Drift._step)
    except ValueError:
        pass
    else:
        raise AssertionError('Source drift accepted')
    worker = (ROOT/'tools/cross_module_gemm_worker.py').read_text()
    compile(worker, '<worker>', 'exec')
    model = ast.parse((ROOT/'progen2/models/progen/modeling_progen.py').read_text())
    block = next(n for n in model.body if isinstance(n, ast.ClassDef) and n.name == 'ProGenBlock')
    forward = next(n for n in block.body if isinstance(n, ast.FunctionDef) and n.name == 'forward')
    assert ast.unparse(forward.body[1]) == 'hidden_states = self.ln_1(hidden_states)'
    assert any(ast.unparse(n) == 'feed_forward_hidden_states = self.mlp(hidden_states)' for n in forward.body)
    assert any(ast.unparse(n) == 'hidden_states = attn_output + feed_forward_hidden_states + residual' for n in forward.body)
    print('PASS: actual-source guard, two-expression-only rewrite, shared LN and original add-order contracts')


def gate_order():
    from cross_module_gemm_worker import require_tokens
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    with tempfile.TemporaryDirectory() as tmp:
        folder=Path(tmp); identity={'commit':'fixture'}
        def put(name, value):
            (folder/name).write_text(json.dumps(value))
        put('status.json',dict(passed=True,mode='tokens',loads=4,graph=True))
        put('identity.json',identity)
        rows=[dict(load=c['id'],outputs=c['reference_outputs'],exact_match=True,
                   finite_last_logits=True,diagnostics={}) for c in cases]
        put('tokens.json',rows)
        put('diagnostics.json',[dict(calls=dict(joined=108,tail=108,old_qkv=0,old_mlp=0))]*4)
        with patch('full_step_graph_common.check_progress'):
            require_tokens(folder,identity)
            rows[0]['outputs']=['wrong'];put('tokens.json',rows)
            try:require_tokens(folder,identity)
            except ValueError:pass
            else:raise AssertionError('Token mismatch accepted before timing')
            rows[0]['outputs']=cases[0]['reference_outputs'];put('tokens.json',rows)
            put('status.json',dict(passed=True,mode='local',loads=4,graph=True))
            try:require_tokens(folder,identity)
            except ValueError:pass
            else:raise AssertionError('Local-only results accepted as Token gate')
    print('PASS: full Token prerequisite rejects mismatch and wrong gate; fixtures, not hardware evidence')


def formal_policy():
    from cross_module_gemm_abba import summarize, review, CONFIG, ORDER
    good={str(i):{stage:([2.]*5 if stage[0]=='A' else [1.8]*5) for stage in ORDER} for i in range(4)}
    assert summarize(good)['decision']=='FORMAL_ABBA_PASS'
    bad=copy.deepcopy(good);bad['3']['B2']=[2.1]*5
    assert summarize(bad)['decision']=='NO_GO'
    bad=copy.deepcopy(good);bad['0']['B1'][0]=float('nan')
    try:summarize(bad)
    except ValueError:pass
    else:raise AssertionError('Nonfinite timing accepted')
    cases=json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);ident={'commit':'fixture'}
        def put(folder,name,value):
            folder.mkdir(parents=True,exist_ok=True)
            (folder/name).write_text(json.dumps(value))
        put(root,'config.json',CONFIG);put(root,'identity.json',ident);put(root,'identity-after.json',ident)
        put(root,'processes.json',[dict(stage=s,exit_code=0) for s in ORDER])
        for stage in ORDER:
            folder=root/stage
            put(folder,'identity.json',ident)
            put(folder,'status.json',dict(passed=True,mode='abba',side=stage[0]))
            put(folder,'environment.json',{})
            put(folder,'runtime.json',{k:'same' for k in ('native_sha256','native_version','extension_sha256','tokenizer_sha256')})
            diagnostics=[dict(kind='capture',calls=dict(joined=108,tail=108,old_qkv=0,old_mlp=0)) for _ in cases]
            raw=[]
            for case in cases:
                b,l,g=(case[k] for k in ('batch_size','prefix_tokens','new_tokens'))
                diag=dict(request=dict(batch=b,prefix=l,generated=g),mode='graph',capacity=l+g,
                          replay_calls=g-1,counter=g,position=l+g-1,visible=l+g-1,all_kv_fp32=True,
                          graph_present=True,kv_pointers=list(range(54)),capture_count=1,graph_object_id=1)
                diagnostics += [dict(kind='request',load=case['id'],phase=phase,
                                     outputs=case['reference_outputs'],diagnostics=diag)
                                for phase in ['warmup']*3+['measured']*5]
                raw.append(dict(load_id=case['id'],runs=[dict(time_s=2. if stage[0]=='A' else 1.8,
                               exact_match=True,same=b*g,total=b*g) for _ in range(5)]))
            put(folder,'diagnostics.json',diagnostics)
            put(folder/'benchmark'/'current','result.json',dict(status='completed',git_commit='fixture',
                submission='/fixture/'+('full_step_graph' if stage[0]=='A' else 'cross_module_gemm'),
                warmup_per_load=3,repeat_per_load=5,loads=raw))
        assert review(root)['decision']=='FORMAL_ABBA_PASS'
        target=root/'B2';d=json.loads((target/'diagnostics.json').read_text())
        d[-1]['outputs']=['incorrect'];put(target,'diagnostics.json',d)
        try:review(root)
        except ValueError:pass
        else:raise AssertionError('Formal Token mismatch accepted')
        d[-1]['outputs']=cases[-1]['reference_outputs']
        d[-1]['diagnostics']=dict(d[-1]['diagnostics'],capture_count=9);put(target,'diagnostics.json',d)
        try:review(root)
        except ValueError:pass
        else:raise AssertionError('Measured Graph recapture accepted')
    print('PASS: four-load formal policy and evidence fixtures; reject weak gain, nonfinite timing, Token mismatch and measured recapture')


def formal_worker_flow():
    import types
    import cross_module_gemm_worker as worker
    from types import SimpleNamespace as NS
    cases=json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    active={};graph=object()
    def diagnostic():
        c=active['case'];b,l,g=(c[k] for k in ('batch_size','prefix_tokens','new_tokens'))
        return dict(request=dict(batch=b,prefix=l,generated=g),mode='graph',capacity=l+g,
                    replay_calls=g-1,counter=g,position=l+g-1,visible=l+g-1,all_kv_fp32=True,
                    graph_present=True,kv_pointers=list(range(54)),capture_count=active['index'])
    solution=NS(metadata={},diagnostics=diagnostic,_request={},_graph=graph,_last_logits=None)
    cuda=NS(**{name:(lambda:0) for name in ('reset_peak_memory_stats','synchronize','memory_allocated',
               'memory_reserved','max_memory_allocated','max_memory_reserved')})
    torch=NS(cuda=cuda,isfinite=lambda x:NS(all=lambda:True))
    contest=types.ModuleType('public_test')
    contest.load_solution=lambda *args,**kwargs:solution
    contest.validate_outputs=lambda value,*args:value
    def benchmark(*args,**kwargs):
        assert sys.argv[sys.argv.index('--warmup')+1]=='3'
        assert sys.argv[sys.argv.index('--repeat')+1]=='5' and '--load' not in sys.argv
        contest.load_solution()
        rows=[]
        for index,c in enumerate(cases):
            active.update(case=c,index=index+1);solution._request={'prefix':c['prefix_tokens']}
            contest.validate_outputs(c['reference_outputs'],c['batch_size'],c['new_tokens'])
            for phase in range(8):
                contest.validate_outputs(c['reference_outputs'],c['batch_size'],c['new_tokens'])
            rows.append(dict(load_id=c['id'],runs=[dict(exact_match=True,same=1,total=1)]*5))
        root=Path(sys.argv[sys.argv.index('--output-root')+1])/'fixture';root.mkdir(parents=True)
        (root/'result.json').write_text(json.dumps({'loads':rows}))
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp)
        with patch.dict(sys.modules,{'public_test':contest}), patch.object(worker,'runtime',return_value=(torch,contest,{})), \
             patch.object(worker,'same_environment'),patch.object(worker,'same_model'), \
             patch.object(worker,'record_model'),patch.object(worker,'instrument_capture'), \
             patch('cross_module_gemm_abba.prerequisite'),patch('runpy.run_path',side_effect=benchmark):
            before=list(sys.argv)
            try:result=worker.screen(out,'B',out/'gate'/'local',out/'gate'/'tokens',formal=True)
            finally:sys.argv[:]=before
        assert result['passed'] and result['formal_abba']
        requests=[r for r in json.loads((out/'diagnostics.json').read_text()) if r['kind']=='request']
        assert len(requests)==32
        assert sum(r['phase']=='measured' for r in requests)==20
    print('PASS: mocked formal worker calls unchanged Benchmark with 3/5 and handles both distinct B4 workloads; no hardware inference')


def pinned_extension():
    import hashlib
    import importlib.util
    import os
    from types import SimpleNamespace as NS
    from mlp_native import runtime
    from cross_module_gemm_worker import pin_verified_extension
    original = runtime.load_native
    name='progen_mlp_native_d9b8d6505cff'
    previous=sys.modules.get(name)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);gate=root/'gate';gate.mkdir();out=root/'out';out.mkdir()
            binary=root/(name+'.so');binary.write_bytes(b'local mock artifact; not a real extension')
            digest=hashlib.sha256(binary.read_bytes()).hexdigest()
            (gate/'runtime.json').write_text(json.dumps({'extension_sha256':digest}))
            native=NS(__file__=str(binary))
            spec=NS(loader=NS(exec_module=lambda module:None))
            with patch.dict(os.environ,{'PROGEN_MLP_NATIVE_SO':str(binary)}), \
                 patch.object(importlib.util,'spec_from_file_location',return_value=spec), \
                 patch.object(importlib.util,'module_from_spec',return_value=native):
                pin_verified_extension(gate,out)
                assert runtime.load_native() is native
                assert json.loads((out/'extension-pin.json').read_text())['sha256']==digest
                binary.write_bytes(b'changed')
                try:pin_verified_extension(gate,out)
                except ValueError:pass
                else:raise AssertionError('Wrong binary hash accepted')
    finally:
        runtime.load_native=original
        if previous is None:sys.modules.pop(name,None)
        else:sys.modules[name]=previous
    print('PASS: opt-in direct artifact loader preserves exact hash and rejects changed binary; mocked load only')


def cpu():
    import torch
    from torch.nn import functional as F
    torch.manual_seed(20261102)
    # Real CPU FP32, deliberately unequal branch widths. Include B>1 strided slices.
    for batch in (1, 4, 8):
        width = 16
        x = torch.randn(batch, 1, width)
        wq, wi = torch.randn(3*width, width), torch.randn(4*width, width)
        bias = torch.randn(4*width)
        original = (wq.clone(), wi.clone(), bias.clone())
        q, u = project(x, torch.cat((wq, wi)), bias, width)
        torch.testing.assert_close(q, F.linear(x, wq), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(u, F.linear(x, wi)+bias, rtol=1e-5, atol=1e-5)
        assert q.shape == (batch, 1, 3*width) and u.shape == (batch, 1, 4*width)
        assert q.view(batch, 1, 2, 24).shape == (batch, 1, 2, 24)
        assert u.is_contiguous()
        for a, b in zip((wq, wi, bias), original):
            assert torch.equal(a, b)
        # Test the transformed entire _step with deterministic identity RoPE/Attention,
        # so it verifies both branch wiring and residual ordering beyond a local Linear.
        source = ROOT/'full_step_graph/solution.py'
        tree = ast.parse(source.read_text())
        step = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == '_step')
        ns = {}; exec(compile(ast.Module(body=[step], type_ignores=[]), str(source), 'exec'), ns)
        step_a, step_b = ns['_step'], joined_step(ns['_step'])
        from types import SimpleNamespace as NS
        block = NS(ln_1=torch.nn.LayerNorm(width),
                   attn=NS(qkv_proj=torch.nn.Linear(width, 3*width, bias=False),
                           out_proj=torch.nn.Linear(width, width, bias=False), resid_dropout=torch.nn.Identity()),
                   mlp=torch.nn.Sequential(torch.nn.Linear(width,4*width), torch.nn.GELU(),
                                           torch.nn.Linear(4*width,width)))
        block._mlp_decode = block.mlp
        model = NS(transformer=NS(drop=torch.nn.Identity(), wte=torch.nn.Embedding(32,width),
                                  ln_f=torch.nn.LayerNorm(width)), lm_head=torch.nn.Linear(width,32))
        def state():
            return NS(_key=(batch,4), _position=torch.tensor(0), _visible=torch.zeros(4,dtype=torch.bool),
                      _input=torch.ones(batch,1,dtype=torch.long), _keys=[torch.zeros(batch,2,4,8)],
                      _values=[torch.zeros(batch,2,4,8)], model=model, blocks=[block], width=width,
                      heads=2, head_width=8, _rope=lambda q,k,*args:(q,k), sin=None, cos=None,
                      scales=[1/8**0.5], allowed_ids=torch.arange(20), _tokens=torch.zeros(batch,4,dtype=torch.long),
                      _counter=torch.tensor(0))
        a,b = state(),state()
        weight = torch.cat((block.attn.qkv_proj.weight,block.mlp[0].weight))
        b._joined_projection = lambda layer,t: project(t,weight,block.mlp[0].bias,width)
        b._joined_tail = lambda layer,t: block.mlp[2](block.mlp[1](t))
        with torch.inference_mode():
            step_a(a); step_b(b)
        torch.testing.assert_close(a._last_logits,b._last_logits,rtol=1e-5,atol=1e-5)
        assert torch.equal(a._tokens,b._tokens)
        assert torch.equal(a._position,b._position)
    print('PASS: CPU toy FP32 split/bias/weight immutability and whole-step logits/state, B1/B4/B8; not model/DCU acceptance')


if __name__ == '__main__':
    p=argparse.ArgumentParser(); p.add_argument('--cpu',action='store_true'); args=p.parse_args()
    static()
    gate_order()
    formal_policy()
    formal_worker_flow()
    pinned_extension()
    if args.cpu: cpu()
