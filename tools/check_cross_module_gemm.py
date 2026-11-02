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
    if args.cpu: cpu()
