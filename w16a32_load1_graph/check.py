"""CPU-only checks: combined class order and the frozen formal ABBA gate."""
import ast
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from load23.confirm_policy import compare

LOADS = ('load1_b1_l32_g256', 'load2_b8_l32_g256', 'load3_b4_l32_g512', 'load4_b4_l512_g64')


def synthetic(a, b):
    return {load: {stage: [a[i] if stage[0] == 'A' else b[i]] * 5 for stage in ('A1', 'B1', 'B2', 'A2')}
            for i, load in enumerate(LOADS)}


def main():
    tree = ast.parse((ROOT / 'w16a32_load1_graph/solution.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    assert [ast.unparse(b) for b in cls.bases] == ['Verify', 'W16']
    assert not any(isinstance(n, ast.FunctionDef) and n.name in ('__init__', 'generate', '_allocate')
                   for n in cls.body)
    gate = lambda a, b: compare(synthetic(a, b), 'A', 'B', {0: 1, 1: 1, 2: 1}, (0, 1, 2))['passed']
    assert gate((0.49, 1.26, 2.48, 0.215), (0.39, 1.19, 2.34, 0.215))
    assert not gate((0.49, 1.26, 2.48, 0.215), (0.39, 1.19, 2.34, 0.2175))  # Load4 regress >1%
    assert not gate((0.49, 1.26, 2.48, 0.215), (0.39, 1.255, 2.34, 0.215))  # Load2 <1%
    assert not gate((0.49, 1.26, 2.48, 0.215), (0.49, 1.19, 2.34, 0.215))   # Load1 no gain
    run = (ROOT / 'w16a32_load1_graph/run.py').read_text()
    assert "warmup=3, repeat=5" in run and "{0: 1, 1: 1, 2: 1}, (0, 1, 2)" in run
    worker = (ROOT / 'w16a32_load1_graph/worker.py').read_text()
    assert 'range(3)' in worker and 'range(5)' in worker
    print('Combined MRO and formal ABBA gate (Load1/2/3 >=1%, separation, <1% regressions): PASS')


if __name__ == '__main__':
    main()
