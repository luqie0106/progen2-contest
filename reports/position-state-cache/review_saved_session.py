"""Audit one explicit saved session; never run inference or modify source artifacts."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics as st
import subprocess

ROOT = Path(__file__).resolve().parents[2]


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--session', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    session = args.session.resolve()
    hashes = {}

    def read(path):
        raw = path.read_bytes()
        hashes[str(path.relative_to(session))] = sha(raw)
        return json.loads(raw)

    manifest = read(session/'manifest.json')
    identity = manifest['source_identity']
    pin = identity['commit']
    assert manifest['status'] == 'completed'
    assert [r['name'] for r in manifest['processes']] == ['position-values','numerical-A','numerical-B','micro','A1','B1','B2','A2']
    assert all(r['exit_code'] == 0 for r in manifest['processes'])
    for path, expected in identity['source_sha256'].items():
        raw = subprocess.check_output(['git','show',f'{pin}:{path}'], cwd=ROOT)
        assert sha(raw) == expected, ('source hash mismatch', path)
    cases = json.loads(subprocess.check_output(['git','show',f'{pin}:public_test_data/public_cases.json'],cwd=ROOT))['loads']
    expected = {c['id']:c for c in cases}
    runtime0 = read(session/'numerical-A/runtime.json')
    model_hash = identity['source_sha256']['progen2/models/progen/modeling_progen.py']

    def check_runtime(label):
        record = read(session/label/'runtime.json')
        for key in ('torch','hip','device','model_class_sha256','model_config'):
            assert record[key] == runtime0[key], (label,key)
        assert record['model_class_sha256'] == model_hash
        meta = record['metadata']
        assert meta['precision'] == 'fp32' and meta['attention_backend'] == 'sdpa-math'
        assert meta['qkv_layout'] == 'native' and meta['grouped_modules'] == meta['patched_mlp_modules'] == 27
        assert not meta['compile_enabled'] and not meta['kv_cache_optimization']
        cached = label in ('numerical-B','B1','B2')
        assert bool(meta.get('position_state_cache')) == cached

    numerical = []
    for label in ('numerical-A','numerical-B'):
        check_runtime(label)
        result = read(session/label/'result.json')
        rows = read(session/label/'outputs.json')
        assert result['status']=='passed' and result['checks']==rows and len(rows)==4
        assert {r['load'] for r in rows} == set(expected)
        for r in rows:
            c=expected[r['load']]
            assert r['outputs']==c['reference_outputs'] and not r['differences']
            assert r['same']==r['total']==c['batch_size']*c['new_tokens']
        numerical.append(sum(r['total'] for r in rows))
    values=read(session/'position-values.json')
    assert values['status']=='passed' and values['device']=='cuda:0'
    gate=read(session/'numerical_gate.json')
    assert gate['status']=='passed' and gate['source_identity']==identity
    measurements=[]
    stages={}
    for label in ('A1','B1','B2','A2'):
        check_runtime(label)
        paths=list((session/label/'raw').glob('*/result.json'))
        assert len(paths)==1
        result=read(paths[0])
        assert result['status']=='completed' and result['git_commit']==pin
        assert result['warmup_per_load']==3 and result['repeat_per_load']==5
        assert result['git_branch']==identity['branch']
        assert '\n'.join(result['git_status'].splitlines()[1:])==manifest['git_status']
        assert {r['load_id'] for r in result['loads']}==set(expected)
        outputs=read(session/label/'outputs.json')
        assert len(outputs)==20
        captured={(r['load'],r['run']):r for r in outputs}
        assert len(captured)==20
        stages[label]={}
        for load in result['loads']:
            key=load['load_id'];c=expected[key]
            assert len(load['runs'])==5
            assert [r['iteration'] for r in load['runs']]==[1,2,3,4,5]
            stages[label][key]=[r['time_s'] for r in load['runs']]
            for r in load['runs']:
                out=captured[(key,r['iteration'])]
                assert out['outputs']==c['reference_outputs'] and not out['differences']
                assert out['time_s']==r['time_s']
                assert out['same']==r['same']==r['total']==c['batch_size']*c['new_tokens']
                assert r['exact_match']
                measurements.append(dict(stage=label,load=key,iteration=r['iteration'],time_s=r['time_s'],same=r['same'],total=r['total']))
    saved=read(session/'summary.json')
    per_load=[]
    for key in sorted(expected):
        means={label:st.mean(rows[key]) for label,rows in stages.items()}
        a=st.mean(stages['A1'][key]+stages['A2'][key]);b=st.mean(stages['B1'][key]+stages['B2'][key])
        change=100*(b/a-1)
        old=next(r for r in saved['loads'] if r['load']==key)
        assert math.isclose(change,old['time_change_pct'],rel_tol=0,abs_tol=1e-10)
        pairs=[100*(means['B1']/means['A1']-1),100*(means['B2']/means['A2']-1)]
        assert all(math.isclose(x,y,rel_tol=0,abs_tol=1e-10) for x,y in zip(pairs,old['process_pair_change_pct']))
        per_load.append(dict(load=key,A_mean_s=a,B_mean_s=b,time_change_pct=change,process_pair_change_pct=pairs,
                             stage_means_s=means,A_stdev_s=st.stdev(stages['A1'][key]+stages['A2'][key]),
                             B_stdev_s=st.stdev(stages['B1'][key]+stages['B2'][key]),
                             A_process_drift_pct=100*(means['A2']/means['A1']-1),
                             B_process_drift_pct=100*(means['B2']/means['B1']-1)))
    micro=read(session/'micro/result.json')
    assert (micro['torch'],micro['hip'],micro['device'])==(runtime0['torch'],runtime0['hip'],runtime0['device'])
    assert len(micro['rows'])==12
    for r in micro['rows']:
        assert r['repeat']==50 and len(r['wall_samples'])==50
        assert st.median(x['enqueue_us'] for x in r['wall_samples'])==r['median_enqueue_us']
    a=sum(r['A_mean_s'] for r in per_load);b=sum(r['B_mean_s'] for r in per_load)
    audit=dict(status='offline_checks_passed',decision='MICROBENCH_GAIN_ONLY',source_commit=pin,
               source_files_checked=len(identity['source_sha256']),session=str(session),
               environment={k:runtime0[k] for k in ('torch','hip','device')},
               numerical_positions_per_side=numerical,benchmark_measurements=len(measurements),
               benchmark_same=sum(r['same'] for r in measurements),benchmark_total=sum(r['total'] for r in measurements),
               loads=per_load,overall=dict(A_sum_load_means_s=a,B_sum_load_means_s=b,time_change_pct=100*(b/a-1)),
               micro=micro['rows'],input_sha256=hashes,
               limits=['Two process pairs; descriptive statistics only', 'No new inference or profiling',
                       'No complete-model profiler requested in this session; no bottleneck cause established'])
    args.out.mkdir(parents=True,exist_ok=False)
    (args.out/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
    with (args.out/'measurements.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(measurements[0]),lineterminator='\n');writer.writeheader();writer.writerows(measurements)
    print(f'PASS: {audit["source_files_checked"]} source files, 80 measurements, {audit["benchmark_same"]}/{audit["benchmark_total"]} positions, micro medians and saved summary; originals unchanged')


if __name__=='__main__':
    main()
