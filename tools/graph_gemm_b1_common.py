"""Reuse the exact previous evidence; observe actual routing during capture only."""
import json
import tarfile
from pathlib import Path
from mlp_native_common import ROOT, sha

EVIDENCE_SHA = '8870a6702387cc25f7104946530b9cceb5e467921ebf4871aa03dc5794a128f2'
PREVIOUS_SHA = '79e016133bf82c3e414b00f6a9df59fa9fc323c5'


def reuse_evidence(path):
    if sha(path) != EVIDENCE_SHA:
        raise ValueError('Require exact graph-gemm-20261102T225037.tar evidence')
    with tarfile.open(path) as archive:
        prefix = 'graph-gemm-20261102T225037/'
        read = lambda name: json.load(archive.extractfile(prefix+name))
        previous = read('identity.json')
        if previous['commit'] != PREVIOUS_SHA or not read('kernel/status.json')['passed']:
            raise ValueError('Previous local numerical evidence did not pass')
        for name in ('graph_gemm_specialization/kernel.py', 'graph_gemm_specialization/solution.py',
                     'cross_module_gemm/core.py', 'cross_module_gemm/solution.py', 'full_step_graph/solution.py'):
            if sha(ROOT/name) != previous['sources'][name]:
                raise ValueError('Reused inference source differs: '+name)
        report = read('review.json')
        if report['decision'] != 'NO_GAIN' or not report['kernel']['loads'][0]['passed']:
            raise ValueError('Require original rejected combination and positive M1 evidence')
    return dict(path=str(Path(path).resolve()), archive_sha256=EVIDENCE_SHA,
                previous_commit=PREVIOUS_SHA, reused_numerical_inputs=243,
                previous_combination='NO_GAIN', local_tests_rerun=False, kernel_redesigned=False)


def check_routes(rows, side):
    expected_shapes = [(1,288),(8,288),(4,544),(4,576)]
    if [(r['batch'],r['capacity']) for r in rows] != expected_shapes:
        raise ValueError('Incomplete or reordered four-load capture routes')
    for row in rows:
        specialized = side == 'B' and row['batch'] == 1
        expected = dict(specialized=108 if specialized else 0, control=0 if specialized else 108)
        if row['calls'] != expected:
            raise ValueError('Unexpected actual projection capture route: '+str(row))


def observe_routes(solution, side):
    import cross_module_gemm.solution as control_module
    import graph_gemm_specialization.kernel as kernel_module
    # Benchmark loads entry files under a generated module name. For A, patch
    # that actual method namespace, not a second normally imported Control.
    control_globals = (solution._joined_projection.__func__.__globals__
                       if side == 'A' else control_module.__dict__)
    capture, rows = solution._capture, []
    def observed_capture():
        calls = dict(specialized=0, control=0)
        original_kernel, original_control = kernel_module.joined_linear, control_globals['project']
        def specialized(*args, **kwargs):
            calls['specialized'] += 1
            return original_kernel(*args, **kwargs)
        def control(*args, **kwargs):
            calls['control'] += 1
            return original_control(*args, **kwargs)
        kernel_module.joined_linear, control_globals['project'] = specialized, control
        try:
            capture()
        finally:
            kernel_module.joined_linear, control_globals['project'] = original_kernel, original_control
            rows.append(dict(batch=solution._key[0], capacity=solution._key[1], calls=calls))
        row = rows[-1]
        wanted = dict(specialized=108, control=0) if side == 'B' and row['batch']==1 else dict(specialized=0,control=108)
        if calls != wanted:
            raise ValueError('Incorrect actual capture route: '+str(row))
    solution._capture = observed_capture
    return rows
