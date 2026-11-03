"""CPU wiring/failure checks, or offline recomputation of one evidence directory."""
import argparse
import importlib.util
import json
import math
from pathlib import Path
import statistics as S
import sys
import types
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from load23.policy import ORDER, summarize


def cpu():
    # Import the actual generated step chain and its source guards. No GPU execution.
    if importlib.util.find_spec('triton') is None:
        triton, tl = types.ModuleType('triton'), types.ModuleType('triton.language')
        triton.jit = lambda fn: fn
        triton.language = tl
        tl.constexpr = object()
        sys.modules.update({'triton': triton, 'triton.language': tl})
    from load23_joined import solution as joined
    from load23_attention import solution as attention
    from load23_combined.solution import Solution as Combined
    from load23_scoped.solution import Solution as Scoped
    from load23_scoped.config import JOINED_SHAPES
    from long_kv_attention.solution import Solution as Control
    assert callable(joined.Solution._step) and callable(attention.Solution._step)
    assert Combined._joined_projection is joined.Solution._joined_projection
    assert Combined._allocate is attention.Solution._allocate
    assert Combined.fused_attention is attention.Solution.fused_attention
    subject = object.__new__(joined.Solution)
    subject._joined_weights, subject._joined_biases = ['w'], ['b']
    with patch.object(joined, 'project', return_value=(('q', 'm'), None)) as project:
        assert subject._joined_projection(0, 'x') == ('q', 'm')
        project.assert_called_once_with('x', 'w', 'b', persistent=False, workers=168)
    sentinel = object()
    def allocate(self, batch, capacity):
        self._attention_fn = sentinel
        self._key = (batch,capacity)
    subject = object.__new__(attention.Solution)
    with patch.object(Control, '_allocate', allocate):
        for shape in ((8,288), (4,544), (1,288), (4,576), (8,288), (1,40)):
            subject._allocate(*shape)
            active = getattr(subject._attention_fn, '__self__', None) is subject
            assert active == (shape == (8,288)), 'Shape switch leaked candidate route'
        combined = object.__new__(Combined)
        for shape in ((8,288), (4,544), (1,288), (4,576), (8,288), (1,40)):
            combined._allocate(*shape)
            assert (getattr(combined._attention_fn,'__self__',None) is combined) == (shape == (8,288))
        scoped = object.__new__(Scoped)
        for shape in ((1,288),(8,288),(4,544),(1,288),(4,576),(8,544),(4,288),(8,40),(1,40),(8,288)):
            scoped._allocate(*shape)
            expected = joined.Solution._joined_projection if shape in JOINED_SHAPES else Control._joined_projection
            assert scoped._joined_projection.__func__ is expected, 'Scoped projection leaked across shape switch'
            assert (getattr(scoped._attention_fn,'__self__',None) is scoped) == (shape == (8,288))
            before = scoped._joined_projection.__func__
            scoped._allocate(*shape)
            assert scoped._joined_projection.__func__ is before, 'Same-shape routing is unstable'
        scoped._joined_weights, scoped._joined_biases = ['w'],['b']
        with patch.object(joined,'project',return_value=(('q','m'),None)) as project:
            scoped._allocate(8,288)
            assert scoped._joined_projection(0,'x') == ('q','m')
            project.assert_called_once_with('x','w','b',persistent=False,workers=168)
    # Reject a good combined mean whose second mirror regresses.
    def samples(b1=.97, b2=.97):
        return {str(i): dict(A1=[1.]*5, A2=[1.]*5, B1=[b1]*5, B2=[b2]*5) for i in range(4)}
    report = summarize(samples(), 'joined')
    assert report['decision'] == 'POSITIVE_CANDIDATE'
    assert json.loads(json.dumps(report)) == report, 'Saved report cannot be exactly recomputed'
    assert summarize(samples(.94, 1.001), 'joined')['decision'] == 'NO_GAIN'
    data = samples(); data['2']['B2'] = [1.1]*5
    assert summarize(data, 'joined')['decision'] == 'NO_GAIN'
    for broken in (float('nan'), -1., 0.):
        data = samples(); data['0']['A1'][0] = broken
        try: summarize(data, 'joined')
        except ValueError: pass
        else: raise AssertionError('Accepted invalid raw timing')
    from load23.confirm_policy import summarize_confirmation
    def confirmation():
        return {str(i): {arm+n:[time]*5 for n in ('1','2') for arm,time in
                        (('A',1.),('T',.9 if i==1 else 1.),('C',.87 if i==1 else .97 if i==2 else .995))}
                for i in range(4)}
    result = summarize_confirmation(confirmation())
    assert result['decision'] == 'COMBINATION_CONFIRMED'
    assert json.loads(json.dumps(result)) == result
    data = confirmation(); data['2']['C1']=data['2']['C2']=[1.]*5
    assert summarize_confirmation(data)['decision'] == 'ATTENTION_CONFIRMED_COMBINATION_NO_GAIN'
    data = confirmation(); data['0']['T2']=[1.02]*5
    assert summarize_confirmation(data)['decision'] == 'NO_GO_CONFIRMATION', 'Mirror regression guard ignored'
    data = confirmation(); data['0'].pop('C2')
    try: summarize_confirmation(data)
    except ValueError: pass
    else: raise AssertionError('Accepted incomplete six-arm confirmation')
    from load23.scoped_policy import summarize_scoped
    scoped_result = summarize_scoped(confirmation())
    assert scoped_result['decision'] == 'SCOPED_PERFORMANCE_CONFIRMED'
    assert json.loads(json.dumps(scoped_result)) == scoped_result
    data = confirmation(); data['0']['C1']=[1.02]*5
    assert summarize_scoped(data)['decision'] != 'SCOPED_PERFORMANCE_CONFIRMED'
    assert 'candidate' not in result['policy'], 'Original frozen policy was mutated'
    print('CPU_CHECK_PASS: actual import/source guards, routing, policy failure cases; GPU NOT_RUN')


def offline(folder):
    read = lambda p: json.loads(p.read_text())
    if (folder/'exit-code.txt').read_text().strip() != '0': raise ValueError('Run failed; inspect failure.json and logs')
    local = read(folder/'local.json'); variant = local['variant']
    rows = local['rows']
    batches = (1,4,8) if variant == 'joined' else (8,)
    expected = {(b,l,p) for b in batches for l in (0,13,26) for p in (32,159,286)}
    observed = [(r['batch'],r['layer'],r['position']) for r in rows]
    if len(observed) != len(expected) or set(observed) != expected: raise ValueError('Missing/duplicate local samples')
    for r in rows:
        if not r['acceptable'] or not r['finite'] or (variant == 'joined' and not r['exact']): raise ValueError('Numerical gate failed')
        for xs in r['samples_us'].values():
            if len(xs) != 20 or any(not math.isfinite(x) or x <= 0 for x in xs): raise ValueError('Invalid local timing')
        delta = 100*(1-S.median(r['samples_us']['B'])/S.median(r['samples_us']['A']))
        if abs(delta-r['reduction_pct']) > 1e-9: raise ValueError('Local reduction mismatch')
    reductions = {b: 100*(1-sum(S.median(r['samples_us']['B']) for r in rows if r['batch']==b)/sum(S.median(r['samples_us']['A']) for r in rows if r['batch']==b)) for b in batches}
    for b, value in reductions.items():
        if abs(local['batch_reduction_pct'][str(b)]-value) > 1e-9: raise ValueError('Local aggregate mismatch')
    passed = all(x >= (1 if variant=='joined' else 3) for x in reductions.values()) and all(r['reduction_pct'] > -1 for r in rows)
    if local['decision'] != ('LOCAL_PASS' if passed else 'NO_GAIN'): raise ValueError('Local decision mismatch')
    report = read(folder/'report.json')
    if 'full_generation' not in report:
        from long_kv_attention.run_screen import stage_check
        if not passed: raise ValueError('Full generation after failed local gate')
        cases = read(folder/'cases.json')['loads']
        for stage in ('tokens-A','tokens-C'): stage_check(folder/stage, 'tokens', 'candidate', cases)
        raws = {s:stage_check(folder/s, 'bench', 'candidate', cases) for s in ORDER}
        samples = {c['id']:{s:[r['time_s'] for r in raws[s]['loads'][i]['runs']] for s in ORDER} for i,c in enumerate(cases)}
        if summarize(samples, variant) != report: raise ValueError('Complete-generation report mismatch')
    elif report['decision'] != local['decision']: raise ValueError('Local-only decision mismatch')
    print('OFFLINE_CHECK_PASS', report['decision'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', type=Path)
    args = parser.parse_args()
    offline(args.run) if args.run else cpu()
