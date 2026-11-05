"""CPU-only checks: Load1 W16 verifier configs are compiled for M=17 and divide every shape."""
import ast
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]


def main():
    source = (ROOT / 'load1_w16/solution.py').read_text()
    consts = {n.targets[0].id: ast.literal_eval(n.value) for n in ast.parse(source).body
              if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    hip = (ROOT / 'hip_gemv/gemv.hip').read_text()
    m, ks, (bk, bs) = consts['VERIFY_ROWS'], consts['JOINED_KSPLIT'], consts['BK']
    assert m == 17 and 'TL(17, 64, 1, %d)' % ks in hip and 'BK(17, %d, %d)' % (bk, bs) in hip
    assert 4608 % 64 == 0 and 6144 % 64 == 0 and 1536 % (8 * ks) == 0
    for k in (6144, 1536):
        assert k % (8 * bk * bs) == 0 and bs * m * 1536 <= 1 << 20
    # Replacements are scoped to the verifier capture and restored in finally.
    assert source.count('finally:') == 1 and 'core.project = original[0]' in source
    assert "self._verify_graphs.pop((1, 288))" in source
    assert "{0: 1}, (0,))" in (ROOT / 'load1_w16/run.py').read_text()
    assert re.search(r"from gelu_fused.solution import Solution as Control", (ROOT / 'load1_w16/worker.py').read_text())
    print('Load1 W16 verifier configs and scoping: PASS')


if __name__ == '__main__':
    main()
