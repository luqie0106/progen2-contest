#!/usr/bin/env python3
"""CPU routing/protocol fixtures only; never rerun the 243-input DCU gate."""
import ast
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace, MethodType
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from graph_gemm_b1_common import check_routes, observe_routes, reuse_evidence


def main():
    class Control:
        def _joined_projection(self, layer, x):
            return 'control'
        def generate(self):
            pass
    class Previous(Control):
        def _joined_projection(self, layer, x):
            return 'specialized'
    tree = ast.parse((ROOT/'graph_gemm_b1_only/solution.py').read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef))
    namespace = dict(Control=Control, Previous=Previous)
    exec(compile(ast.Module(body=[cls], type_ignores=[]), '<b1-dispatch>', 'exec'), namespace)
    candidate = namespace['Solution']()
    for m in (1,4,8):
        assert candidate._joined_projection(0, SimpleNamespace(shape=(m,1,1536))) == ('specialized' if m==1 else 'control')
    assert type(candidate).generate is Control.generate  # Prefill/generation inherited.
    packages = {name:ModuleType(name) for name in ('cross_module_gemm','graph_gemm_specialization')}
    control, kernel = ModuleType('cross_module_gemm.solution'), ModuleType('graph_gemm_specialization.kernel')
    control.project = lambda *args: None
    kernel.joined_linear = lambda *args: None
    packages['cross_module_gemm'].solution = control
    packages['graph_gemm_specialization'].kernel = kernel
    packages.update({'cross_module_gemm.solution':control, 'graph_gemm_specialization.kernel':kernel})
    with patch.dict(sys.modules, packages):
        for side in ('A','B'):
            solution = SimpleNamespace(_key=None)
            # Model the Benchmark's dynamically named control entry explicitly.
            dynamic_globals = dict(project=lambda *args:None)
            exec('def projection(self, *args): return project(*args)', dynamic_globals)
            solution._joined_projection = MethodType(dynamic_globals['projection'], solution)
            def capture():
                target = (kernel.joined_linear if side=='B' and solution._key[0]==1
                          else dynamic_globals['project'] if side=='A' else control.project)
                for _ in range(108):
                    target()
            solution._capture = capture
            rows = observe_routes(solution, side)
            for key in ((1,288),(8,288),(4,544),(4,576)):
                solution._key = key
                solution._capture()
            check_routes(rows, side)
            rows[2]['calls'] = dict(specialized=108,control=0)
            try:
                check_routes(rows, side)
            except ValueError:
                pass
            else:
                raise AssertionError('Unexpected B4 specialization accepted')
    if len(sys.argv) == 2:
        record = reuse_evidence(Path(sys.argv[1]))
        assert record['reused_numerical_inputs'] == 243 and not record['local_tests_rerun']
    print('PASS: B1-only dispatch, inherited generate, capture branch counting and B4 rejection; GPU NOT_TESTED')


if __name__ == '__main__':
    main()
