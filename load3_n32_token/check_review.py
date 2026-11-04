"""Exercise offline full-token and timing gates using synthetic saved records."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
from load3_n32_token import run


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
                                    (run.TARGET, 4, 512),
                                    ('load4_b4_l512_g64', 4, 64)]]
        cases[3]['prefix_tokens'] = 512
        put(root / 'public_test_data/public_cases.json', {'loads': cases})
        blob = b'accepted binary'
        digest = hashlib.sha256(blob).hexdigest()
        put(root / 'fc_out_full/prerequisite.json',
            {'runtime_identity': {'extension_sha256': 'native'},
             'candidate_kernels': {'4': {'partial': digest, 'finish': digest}}})
        put(folder / 'policy.json', run.POLICY)
        put(folder / 'execution.json', {'head': 'fake', 'sources': {}})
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
            put(out / 'fc-out-kernels.json', kernels)
            if arm == 'B':
                put(out / 'joined-n32-kernel.json', kernels['partial'])
            records = []
            for index, case in enumerate(cases if mode == 'tokens' else [case for case in cases for _ in range(4)]):
                target = case['id'] == run.TARGET
                warmup = mode == 'bench' and index % 4 == 0
                row = dict(load=case['id'], warmup=warmup, timed=mode == 'bench' and not warmup,
                           elapsed_s={'A1': 1.0, 'B1': 0.99, 'B2': 1.005, 'A2': 1.0}.get(stage, 1.0),
                           outputs=case['reference_outputs'], capture_before=1, capture_after=1,
                           compile={'available': True, 'new_backend_invocations': 0},
                           n32_active=target and arm == 'B')
                if target:
                    row['diagnostics'] = dict(request=dict(batch=4, prefix=32, generated=512),
                        mode='graph', capacity=544, replay_calls=511, counter=512, position=543,
                        visible=543, all_kv_fp32=True, graph_present=True, kv_pointers=list(range(54)))
                records.append(row)
            put(out / 'records.json', records)
        with patch.object(run, 'ROOT', root):
            assert run.review(folder)['decision'] == 'SCREEN_CANDIDATE'
            path = folder / 'B1/records.json'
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
