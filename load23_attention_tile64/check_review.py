"""Exercise offline full-token and timing gates using synthetic saved records."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
from load23_attention_tile64 import run


def put(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def main():
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        folder = root / 'evidence'
        cases = [dict(id=name, batch_size=b, prefix_tokens=32, new_tokens=n,
                      reference_outputs=['A' * n] * b)
                 for name, b, n in [('load1_b1_l32_g256', 1, 256),
                                    ('load2_b8_l32_g256', 8, 256),
                                    ('load3_b4_l32_g512', 4, 512),
                                    ('load4_b4_l512_g64', 4, 64)]]
        cases[3]['prefix_tokens'] = 512
        put(root / 'public_test_data/public_cases.json', {'loads': cases})
        blob = b'accepted binary'
        digest = hashlib.sha256(blob).hexdigest()
        put(root / 'fc_out_full/prerequisite.json',
            {'runtime_identity': {'extension_sha256': 'native'},
             'candidate_kernels': {'4': {'partial': digest, 'finish': digest}, '8': {'partial': digest, 'finish': digest}}})
        put(folder / 'policy.json', run.POLICY)
        put(folder / 'execution.json', {'head': 'fake', 'base': run.BASE,
            'sources': {name: hashlib.sha256(name.encode()).hexdigest() for name in run.SOURCES}})
        byname = {c['id']: c for c in cases}
        for stage in run.STAGES:
            arm = stage[-1] if stage.startswith('tokens') else stage[0]
            mode = 'tokens' if stage.startswith('tokens') else 'bench'
            out = folder / stage
            put(folder / (stage + '-exit.json'), {'exit_code': 0})
            put(out / 'complete.json', {'arm': arm, 'mode': mode})
            put(out / 'runtime.json', {'extension_sha256': 'native'})
            kernels = {}
            for role in ('partial', 'finish'):
                (out / (role + '.hsaco')).write_bytes(blob)
                kernels[role] = {'hsaco': {'file': role + '.hsaco', 'sha256': digest}}
            put(out / 'fc-out-kernels.json', {'4': kernels, '8': kernels})
            put(out / 'attention-kernels.json', {'4': kernels['partial'], '8': kernels['partial']})
            records = []
            for index, case in enumerate(cases if mode == 'tokens' else [case for case in cases for _ in range(4)]):
                target = case['id'] in run.TARGETS
                warmup = mode == 'bench' and index % 4 == 0
                row = dict(load=case['id'], warmup=warmup, timed=mode == 'bench' and not warmup,
                           elapsed_s={'A': 1.0, 'B': 0.99}.get(stage, 1.0),
                           outputs=case['reference_outputs'], capture_before=1, capture_after=1,
                           compile={'available': True, 'new_backend_invocations': 0},
                           tile_probe_active=target, attention_tile=(64 if arm == 'B' else 128) if target else None,
                           tile64_active=target and arm == 'B')
                if target:
                    row['diagnostics'] = dict(request=dict(batch=case['batch_size'], prefix=32, generated=case['new_tokens']),
                        mode='graph', capacity=32+case['new_tokens'], replay_calls=case['new_tokens']-1,
                        counter=case['new_tokens'], position=31+case['new_tokens'],
                        visible=31+case['new_tokens'], all_kv_fp32=True, graph_present=True, kv_pointers=list(range(54)))
                records.append(row)
            put(out / 'records.json', records)
        with patch.object(run, 'ROOT', root), patch.object(run.subprocess, 'check_output',
                side_effect=lambda args, **kwargs: args[2].split(':', 1)[1].encode()):
            report = run.review(folder)
            assert report['decision'] == 'SCREEN_CANDIDATE'
            assert report['candidate_loads'] == list(run.TARGETS)
            for stage in ('B',):
                path = folder / stage / 'records.json'
                rows = json.loads(path.read_text())
                for row in rows:
                    if row['load'] == run.TARGETS[1] and row['timed']:
                        row['elapsed_s'] = 1.1
                put(path, rows)
            report = run.review(folder)
            assert report['decision'] == 'SCREEN_CANDIDATE'
            assert report['candidate_loads'] == [run.TARGETS[0]]
            for stage in ('B',):
                path = folder / stage / 'records.json'
                rows = json.loads(path.read_text())
                for row in rows:
                    if row['load'] in run.TARGETS and row['timed']:
                        row['elapsed_s'] = 1.1
                put(path, rows)
            assert run.review(folder)['decision'] == 'NO_GAIN'
            path = folder / 'B/records.json'
            rows = json.loads(path.read_text())
            rows[9]['outputs'][0] = 'C' * 512
            put(path, rows)
            try:
                run.review(folder)
            except ValueError as exc:
                assert 'Token mismatch' in str(exc)
            else:
                raise AssertionError('Missing Token mismatch rejection')
        print('Synthetic Token and performance review: PASS')


if __name__ == '__main__':
    main()
