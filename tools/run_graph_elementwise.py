#!/usr/bin/env python3
"""One no-copy-merge candidate: bit/Token/Graph gate -> screen -> positive-only ABBA."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import statistics as S
import subprocess
import sys
import tarfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from mlp_native_common import write
from run_graph_dataflow import samples
from cross_module_gemm_worker import same_environment, same_model
from run_storage import set_run_permissions


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    out.parent.chmod(0o777)
    status = dict(decision='NOT_TESTED', candidate='decode-attention-merge-view',
                  control='graph_dataflow_fusion', automatic_retry=False,
                  screen_rule='any load >=2% reduction; no load regression >=1%',
                  formal_rule='every load >=1%; both mirrored pairs positive; max(B)<min(A)',
                  formal='NOT_RUN')
    def run(name, mode, side='B'):
        env = dict(os.environ, PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0')
        folder = out/name
        with (out/(name+'.log')).open('w') as log:
            result = subprocess.run([sys.executable, str(ROOT/'tools/graph_elementwise_worker.py'),
                                     '--mode', mode, '--side', side, '--out', str(folder)],
                                    cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        write(out/(name+'-exit.json'), dict(exit_code=result.returncode))
        if result.returncode:
            state = json.loads((folder/'status.json').read_text()) if (folder/'status.json').exists() else {}
            if state.get('failure_kind') == 'NUMERICAL_FAILURE':
                status['decision'] = 'NUMERICAL_FAILURE'
            raise RuntimeError('Stopped; see '+str(out/(name+'.log')))
        if mode != 'gate':
            same_environment(out/'gate', json.loads((folder/'environment.json').read_text()))
            same_model(out/'gate', folder)
            gate = json.loads((out/'gate/identity.json').read_text())
            current = json.loads((folder/'identity.json').read_text())
            if gate != current:
                raise ValueError('Execution/source identity changed')
        return folder
    try:
        if subprocess.check_output(['git', 'status', '--porcelain'], cwd=ROOT, text=True).strip():
            raise ValueError('Commit source changes before collecting hardware evidence')
        run('gate', 'gate')
        status['full_token_graph'] = 'PASS: four loads, 4608/4608 tokens plus request isolation'
        a = samples(run('screen-A', 'screen', 'A'))
        b = samples(run('screen-B', 'screen', 'B'))
        reduction = {k: 100*(1-S.mean(b[k])/S.mean(a[k])) for k in a}
        status['screen_reduction_percent'] = reduction
        if max(reduction.values()) < 2 or min(reduction.values()) <= -1:
            status['decision'] = 'NO_GAIN'
            return
        status['formal'] = 'RUNNING'
        legs = {n: samples(run(n, 'abba', n[0])) for n in ('A1', 'B1', 'B2', 'A2')}
        rows = []
        for k in a:
            aa = legs['A1'][k]+legs['A2'][k]; bb = legs['B1'][k]+legs['B2'][k]
            gain = 100*(1-S.mean(bb)/S.mean(aa))
            passed = (gain >= 1 and max(bb) < min(aa) and all(
                S.mean(legs['B'+n][k]) < S.mean(legs['A'+n][k]) for n in ('1', '2')))
            rows.append(dict(load=k, reduction_percent=gain, passed=passed,
                             raw_seconds={n: legs[n][k] for n in legs}))
        status['formal'] = rows
        status['decision'] = 'PERFORMANCE_CANDIDATE' if all(r['passed'] for r in rows) else 'NO_GAIN'
    except BaseException as exc:
        status['error'] = str(exc)
        raise
    finally:
        write(out/'review.json', status)
        set_run_permissions(out)
        archive = Path(str(out)+'.tar')
        with tarfile.open(archive, 'w') as package:
            package.add(out, arcname=out.name)
        archive.chmod(0o777)
        print(json.dumps(status, indent=2), flush=True)
        print('ARCHIVE='+str(archive), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('/public/home/xdzs2026_b0651/results')/
                   ('graph-elementwise-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')))
    args = p.parse_args()
    main(args.out.resolve())
