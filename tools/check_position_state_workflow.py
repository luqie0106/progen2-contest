#!/usr/bin/env python3
"""Offline fixture tests of correctness gates and ABBA accounting; no inference."""
import copy
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace

from run_position_state import ROOT, summarize, verify_numerical_gate, write
from position_state_worker import model_config_record


def main():
    config = dict(id2label={0:'LABEL_0',1:'LABEL_1'}, label2id={'LABEL_0':0,'LABEL_1':1},
                  n_positions=1024, torch_dtype='float32', use_cache=True)
    saved = json.loads(json.dumps(config))
    assert config != saved  # Reproduce the old in-memory versus JSON failure.
    record = model_config_record(SimpleNamespace(to_dict=lambda: config))
    assert record == saved
    changed = copy.deepcopy(config)
    changed['n_positions'] = 2048
    assert model_config_record(SimpleNamespace(to_dict=lambda: changed)) != saved
    changed = copy.deepcopy(config)
    changed['id2label'][0] = 'DIFFERENT'
    assert model_config_record(SimpleNamespace(to_dict=lambda: changed)) != saved
    cases = json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    with tempfile.TemporaryDirectory(prefix='position-workflow-') as tmp:
        session = Path(tmp)
        commit = 'fixture-not-hardware'
        write(session/'manifest.json', dict(source_identity=dict(commit=commit)))
        runtime = dict(torch='fixture', hip='fixture', device='fixture', model_class_sha256='fixture', model_config={})
        for side in ('A','B'):
            folder = session/f'numerical-{side}'
            folder.mkdir()
            write(folder/'runtime.json', runtime)
            checks = [dict(load=c['id'], outputs=c['reference_outputs'], differences=[],
                           same=c['batch_size']*c['new_tokens'],total=c['batch_size']*c['new_tokens']) for c in cases]
            write(folder/'result.json', dict(status='passed',full_workloads=4,checks=checks))
        verify_numerical_gate(session)
        bad = copy.deepcopy(json.loads((session/'numerical-B/result.json').read_text()))
        good = copy.deepcopy(bad)
        # Even forged same/total flags cannot hide an output mismatch.
        first = bad['checks'][0]['outputs'][0]
        replacement = 'A' if first[0] != 'A' else 'C'
        bad['checks'][0]['outputs'][0] = replacement + first[1:]
        write(session/'numerical-B/result.json', bad)
        try:
            verify_numerical_gate(session)
        except AssertionError:
            pass
        else:
            raise AssertionError('Mismatching full output accepted')
        write(session/'numerical-B/result.json', good)
        for label, time in (('A1',10.),('B1',9.),('B2',9.),('A2',10.)):
            folder = session/label
            (folder/'raw/this-run').mkdir(parents=True)
            write(folder/'runtime.json', runtime)
            loads = [dict(load_id=c['id'], runs=[dict(iteration=i+1, time_s=time,
                          same=c['batch_size']*c['new_tokens'],total=c['batch_size']*c['new_tokens'],exact_match=True)
                          for i in range(5)]) for c in cases]
            write(folder/'raw/this-run/result.json',dict(status='completed',git_commit=commit,
                  warmup_per_load=3,repeat_per_load=5,loads=loads))
        summarize(session)
        summary = json.loads((session/'summary.json').read_text())
        assert summary['decision']=='NEED_MORE_EVIDENCE'
        assert len(summary['loads']) == 4
        for row in summary['loads']:
            assert abs(row['time_change_pct']+10) < 1e-12
            assert row['both_pairs_faster']
            assert sum(len(rows) for rows in row['runs'].values()) == 20
        path = session/'B2/raw/this-run/result.json'
        bad = json.loads(path.read_text())
        bad['loads'][0]['runs'][0]['same'] -= 1
        write(path,bad)
        try:
            summarize(session)
        except AssertionError:
            pass
        else:
            raise AssertionError('Mismatching measured run accepted')
    print('PASS: JSON config parity; real config/output changes rejected; all 80 fixture ABBA rows retained; no hardware claims')


if __name__ == '__main__':
    main()
