#!/usr/bin/env python3
"""Dependency-free scheduling/policy fixtures; optional saved-evidence checks."""
import argparse
from contextlib import nullcontext
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace, ModuleType
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from run_load_specialized import CONFIG, select, formal_summary, benchmark, reductions


def checks():
    # Import only the new scheduler with a stub parent: no Torch/CPU inference.
    stub = ModuleType('cross_module_gemm.solution')
    stub.Solution = type('Control', (), {})
    spec = importlib.util.spec_from_file_location('schedule_fixture', ROOT/'load_specialized_execution/solution.py')
    module = importlib.util.module_from_spec(spec)
    with patch.dict(sys.modules, {'cross_module_gemm.solution': stub}):
        spec.loader.exec_module(module)
    for mask in ('0000', '1111', '1010', '0101'):
        for i, shape in enumerate(module.SHAPES):
            assert module.select_plan(shape, mask).startswith('prefill-graph') == (mask[i] == '1')
        assert module.select_plan((4, 64, 64), mask).startswith('original-prefill')
    events = []
    class Tensor:
        shape = (1, 32)
        def __init__(self, value): self.value = value
        def copy_(self, source): self.value = source.value; events.append(('copy', self.value))
    class Graph:
        def replay(self): events.append(('replay', solution._prefill_input.value))
    stream = SimpleNamespace(wait_stream=lambda other: None)
    fake = SimpleNamespace(empty_like=lambda t: Tensor(None), cuda=SimpleNamespace(
        Stream=lambda **kw: stream, current_stream=lambda d: stream,
        stream=lambda s: nullcontext(), synchronize=lambda d: None,
        CUDAGraph=Graph, graph=lambda g: nullcontext()))
    solution = module.Solution.__new__(module.Solution)
    solution.plan_mask = '1111'; solution.device = 'fixture'
    solution._request_tokens = 256
    solution._prefill_captures = solution._prefill_replays = solution._prefill_forward_calls = 0
    solution._math = nullcontext
    solution._original_prefill = lambda **kw: ('result', kw['input_ids'].value)
    solution._release_prefill()
    with patch.dict(sys.modules, {'torch': fake}):
        result = solution._planned_prefill(input_ids=Tensor(11))
        assert solution._prefill_captures == 1 and solution._prefill_forward_calls == 4
        solution._prefill_forward_calls = 0
        assert solution._planned_prefill(input_ids=Tensor(22)) is result
        assert solution._prefill_captures == 1 and solution._prefill_forward_calls == 0
        assert events[-1] == ('replay', 22)  # fresh input copied before reuse
        solution.plan_mask = '0000'
        assert solution._planned_prefill(input_ids=Tensor(33)) == ('result', 33)
        assert solution._prefill_forward_calls == 1
        solution.plan_mask = '1111'; solution._release_prefill()
        solution._planned_prefill(input_ids=Tensor(44))
        assert solution._prefill_captures == 2
    # Exactly one screen selection; rejected loads never get tuned or resampled.
    assert select([dict(reduction_percent=r) for r in (2., 1.99, -1., 3.)]) == '1001'
    legs = {s: {str(i): ([1.]*5 if s[0] == 'A' else [.95]*5) for i in range(4)}
            for s in CONFIG['formal_order']}
    assert formal_summary(legs, '1111')['passed']
    legs['B2']['0'] = [1.1]*5
    assert not formal_summary(legs, '1111')['passed']
    legs['B2']['0'] = [.95]*5
    legs['B1']['1'] = legs['B2']['1'] = [1.011]*5
    assert not formal_summary(legs, '1011')['passed']  # rolled-back load regression
    assert not formal_summary(legs, '0000')['passed']
    pipeline_checks()
    print('PASS: four-load selection, input-copy/replay/reuse/eviction mocks, 2%/1%/ABBA policy')
    print('Scope: static/simple logic only; no Token, HIP Graph or performance acceptance')


def pipeline_checks():
    """Run orchestration with synthetic files, never a hardware result."""
    import run_load_specialized as runner
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    from mlp_native_common import write
    for outcome in ('positive', 'negative', 'worker-failure'):
        seen = []
        def fake_worker(command, **kwargs):
            folder = Path(command[command.index('--out')+1]); folder.mkdir()
            seen.append(folder.name)
            if outcome == 'worker-failure':
                return SimpleNamespace(returncode=1)
            mode = command[command.index('--mode')+1]
            side = command[command.index('--side')+1]
            if mode == 'tokens':
                write(folder/'status.json', dict(passed=True))
            else:
                repeat = int(command[command.index('--repeat')+1])
                rows = []
                for i, case in enumerate(cases):
                    seconds = .95 if outcome == 'positive' and side == 'B' and i == 0 else 1.
                    if (outcome == 'positive' and folder.name == 'screen-B' and i == 1):
                        seconds = 1.02  # initial regression must roll back before ABBA
                    rows.append(dict(load_id=case['id'], runs=[dict(time_s=seconds,
                        exact_match=True, same=1, total=1)]*repeat))
                path = folder/'result.json'
                write(path, dict(status='completed', repeat_per_load=repeat, loads=rows))
                write(folder/'status.json', dict(passed=True, benchmark=str(path)))
            write(folder/'environment.json', {})
            return SimpleNamespace(returncode=0)
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(runner, 'identity', return_value={'commit': 'fixture'}), \
                patch.object(runner, 'git', return_value=runner.BASE+' refs/heads/integration/fp32-optimized'), \
                patch.object(runner.subprocess, 'run', side_effect=fake_worker), \
                patch('cross_module_gemm_worker.same_environment'), \
                patch('cross_module_gemm_worker.same_model'), patch('builtins.print'):
            out = Path(tmp)/'evidence'
            result = runner.run(SimpleNamespace(out=out, expect_sha='fixture'))
            assert out.with_name('evidence.tar.gz').is_file()
            if outcome == 'positive':
                assert result['decision'] == 'GO' and result['selected_mask'] == '1000'
                assert seen == ['tokens-A', 'tokens-B', 'screen-A', 'screen-B', 'tokens-selected',
                                'formal-A1', 'formal-B1', 'formal-B2', 'formal-A2',
                                'premerge-tokens', 'premerge-A', 'premerge-B']
            elif outcome == 'negative':
                assert result['decision'] == 'NO_GO' and len(seen) == 4
            else:
                assert result['decision'] == 'BLOCKED' and seen == ['tokens-A']


def evidence(out):
    def read(name): return json.loads((out/name).read_text())
    report = read('report.json')
    if read('config.json') != CONFIG:
        raise ValueError('Protocol differs from frozen configuration')
    if any(p.get('exit_code') != 0 for p in read('processes.json')):
        raise ValueError('Failed/incomplete worker; retain partial archive')
    if report['decision'] == 'BLOCKED':
        raise ValueError('Blocked run: '+str(report.get('error', report.get('reason'))))
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    baseline_tokens = json.loads((out/'tokens-A/tokens.json').read_text())
    from full_step_graph_common import check_progress
    for folder in sorted(out.glob('*tokens*')):
        if not folder.is_dir(): continue
        status = json.loads((folder/'status.json').read_text())
        if not status.get('passed') or status.get('full_token_loads') != 4 or not status.get('graph'):
            raise ValueError('Incomplete full Token/Graph evidence')
        tokens = json.loads((folder/'tokens.json').read_text())
        if tokens != baseline_tokens or len(tokens) != 15:
            raise ValueError('Incomplete or inconsistent lifecycle Tokens')
        records = json.loads((folder/'diagnostics.json').read_text())
        requests = [r for r in records if r['kind'] == 'request']
        captures = [r for r in records if r['kind'] == 'capture']
        if (len(requests) != 15 or len(captures) != 5 or
                any(r['calls'] != dict(joined=108, tail=108, old_qkv=0, old_mlp=0) for r in captures)):
            raise ValueError('Incomplete actual joined Graph capture evidence')
        for index, record in enumerate(requests):
            case = (cases+cases[:1])[index//3]
            check_progress(record['diagnostics'], 'C', case['batch_size'],
                           case['prefix_tokens'], case['new_tokens'])
            if index % 3 != 1 and record['outputs'] != case['reference_outputs']:
                raise ValueError('Full public Token mismatch')
    a, b = (benchmark(out/('screen-'+s), 2) for s in ('A', 'B'))
    screen = read('screen.json')
    if screen != dict(loads=reductions(a, b), selected_mask=select(reductions(a, b))):
        raise ValueError('Saved screen differs from raw Benchmark')
    if screen['selected_mask'] != report['selected_mask']:
        raise ValueError('Final mask differs')
    if report['decision'] == 'GO':
        legs = {s: benchmark(out/('formal-'+s), 5) for s in CONFIG['formal_order']}
        formal = formal_summary(legs, report['selected_mask'])
        if not formal['passed'] or formal != read('formal.json'):
            raise ValueError('Formal evidence failed')
        premerge = reductions(benchmark(out/'premerge-A', 2), benchmark(out/'premerge-B', 2))
        passed = all(r['reduction_percent'] > -1. and
                     (report['selected_mask'][i] == '0' or r['reduction_percent'] >= 2.)
                     for i, r in enumerate(premerge))
        if premerge != read('premerge.json')['loads'] or not read('premerge.json')['passed'] or not passed:
            raise ValueError('Premerge evidence failed')
    print('OFFLINE_PASS decision='+report['decision'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evidence', type=Path)
    args = parser.parse_args()
    checks()
    if args.evidence: evidence(args.evidence.resolve())
