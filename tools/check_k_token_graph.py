"""CPU dependency/schedule tests; optional offline review of this run's evidence."""
import argparse
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import subprocess
import types
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def control_dependency():
    baseline = subprocess.check_output(
        ['git', 'show', '73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2:full_step_graph/solution.py'], cwd=ROOT)
    current = (ROOT/'full_step_graph/solution.py').read_bytes()
    def solution_tree(data):
        return next(n for n in ast.parse(data).body if isinstance(n, ast.ClassDef) and n.name == 'Solution')
    before, after = solution_tree(baseline), solution_tree(current)
    # Reverse only the reviewed replay-hook extraction, then require every
    # method and class attribute to match the frozen integration exactly.
    after.body = [n for n in after.body if not (isinstance(n, ast.FunctionDef) and n.name == '_replay_decode')]
    class Restore(ast.NodeTransformer):
        replaced = 0
        def visit_Expr(self, node):
            if ast.unparse(node) == 'self._replay_decode(count - 1)':
                self.replaced += 1
                return ast.parse('for _ in range(count-1): self._graph.replay()\nself._last_replays = count-1').body
            return self.generic_visit(node)
    restore = Restore()
    after = restore.visit(after)
    assert restore.replaced == 1
    assert ast.dump(before) == ast.dump(after), 'Unexpected full-step computation change'
    from cross_module_gemm.core import CONTROL_SHA256
    assert hashlib.sha256(current).hexdigest() == CONTROL_SHA256
    # This is the actual class-import path that failed on gfx936, rather than
    # the isolated parent stub used by the CPU scheduling test below.
    from cross_module_gemm.solution import Solution
    from graph_dataflow_compiled_tail.solution import Solution as Combined
    assert callable(Solution._step) and callable(Combined._step)
    print('PASS: frozen-source delta is replay extraction only; actual joined/compiled-tail imports pass')


def cpu_schedule():
    import torch
    parent = types.ModuleType('long_kv_attention.solution')
    parent.Solution = object
    spec = importlib.util.spec_from_file_location('k_token_subject', ROOT/'k_token_graph/solution.py')
    mod = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'long_kv_attention.solution': parent}):
        spec.loader.exec_module(mod)
    torch.manual_seed(77)
    weight = torch.randn(20, 20, dtype=torch.float32)

    def state():
        return dict(token=torch.tensor(3), position=torch.tensor(7),
                    kv=torch.zeros(40, dtype=torch.long), outputs=[])

    def step(s):
        # Next input depends on the previous real FP32 argmax and device state.
        s['kv'][s['position']] = s['token']
        logits = weight[s['token']] + weight[s['kv'][:s['position']+1]].sum(0)*.01
        s['token'] = logits.argmax()
        s['outputs'].append(s['token'].clone())
        s['position'].add_(1)

    class Graph:
        def __init__(self, s, n): self.s, self.n = s, n
        def replay(self):
            for _ in range(self.n): step(self.s)

    for k in (2, 4, 8):
        for count in range(1, 30):
            actual, reference = state(), state()
            subject = mod.Solution.__new__(mod.Solution)
            subject._chunk_size = k
            subject._graph = Graph(actual, 1)
            subject._chunk_graph = Graph(actual, k)
            subject._single_logits, subject._chunk_logits = 'single', 'chunk'
            subject._replay_decode(count-1)
            for _ in range(count-1): step(reference)
            assert torch.equal(actual['kv'], reference['kv'])
            assert torch.equal(actual['position'], reference['position'])
            assert all(torch.equal(a, b) for a, b in zip(actual['outputs'], reference['outputs']))
            chunks, tail = divmod(count-1, k)
            assert subject._replay_sizes == [k]*chunks+[1]*tail
            assert subject._last_replays == chunks+tail
            if count > 1:
                assert subject._decode_logits == ('single' if tail else 'chunk')
    print('PASS: CPU FP32 autoregressive dependency, KV/position, G1 and all tails; HIP capture NOT_TESTED')


def offline(folder):
    from run_k_token_graph import review
    result = review(folder)
    saved = json.loads((folder/'review.json').read_text())
    for key in result:
        if result[key] != saved[key]:
            raise ValueError('Saved review differs: '+key)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    if args.run:
        offline(args.run.resolve())
    else:
        control_dependency()
        cpu_schedule()
