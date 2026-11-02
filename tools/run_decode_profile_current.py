#!/usr/bin/env python3
"""One sequential combination screen -> plain timing -> short real Graph profiling."""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from mlp_native_common import write
from run_storage import set_run_permissions

BASE = 'aa391b66ee79db241e5aca3e4d20dd5df660fed0'
LOADS = ('load1_b1_l32_g256', 'load3_b4_l32_g512')


def main(out):
    out.mkdir(parents=True, exist_ok=False)
    summary = dict(status='running', phase='setup', stages=[], base=BASE,
                   integration_base='3321e466', entry='graph_dataflow_fusion/solution.py',
                   recommendations='Pending actual device timing and attribution; no predetermined bottleneck')
    def git(*args):
        return subprocess.check_output(['git', *args], cwd=ROOT, text=True).strip()
    def run(name, argv):
        summary['phase'] = name
        write(out/'summary.json', summary)
        print('BEGIN '+name, flush=True)
        with (out/(name+'.log')).open('w') as log:
            p = subprocess.run([sys.executable, '-u', *map(str, argv)], cwd=ROOT,
                               stdout=log, stderr=subprocess.STDOUT)
        summary['stages'].append(dict(name=name, exit_code=p.returncode))
        write(out/'summary.json', summary)
        print('END '+name+' exit='+str(p.returncode), flush=True)
        if p.returncode:
            raise RuntimeError(name+' failed; see '+str(out/(name+'.log')))
    try:
        if git('status', '--porcelain', '--untracked-files=no'):
            raise ValueError('Require clean tracked files')
        subprocess.run(['git', 'merge-base', '--is-ancestor', BASE, 'HEAD'], cwd=ROOT, check=True)
        changes = git('diff', '--name-only', BASE, 'HEAD').splitlines()
        if any(not p.startswith(('tools/', 'docs/')) for p in changes):
            raise ValueError('Computation differs from frozen premerge base')
        if not Path(os.environ.get('DECODE_PROFILE_NATIVE_SO', '')).is_file():
            raise ValueError('Set DECODE_PROFILE_NATIVE_SO to the existing premerge native extension; no rebuild')
        summary['execution_sha'] = git('rev-parse', 'HEAD')
        summary['branch'] = git('branch', '--show-current')
        write(out/'identity.json', dict(execution_sha=summary['execution_sha'], branch=summary['branch'],
                                      base=BASE, changed_paths=changes, python=sys.executable,
                                      profiling_tools={p: shutil.which(p) for p in ('rocprof', 'rocprofv2', 'rocprofv3')}))
        env = dict(os.environ, PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0')
        os.environ.update(env)
        run('combination', [ROOT/'tools/run_graph_dataflow.py', '--premerge', '--combination-only',
                            '--out', out/'combination'])
        review = json.loads((out/'combination/review.json').read_text())
        if review['decision'] != 'COMBINATION_PASS':
            raise ValueError('Combination screen did not pass')
        summary['four_load_generation'] = review['benchmark_samples_s']
        summary['four_load_exact_tokens'] = True
        # All unprofiled processes finish before any profiler process is started.
        for mode in ('continuous', 'single', 'profile'):
            for load in LOADS:
                name = mode+'-'+load
                run(name, [ROOT/'tools/decode_profile_current.py', '--mode', mode,
                           '--load', load, '--out', out/name])
                summary.setdefault(mode, {})[load] = json.loads((out/name/(mode+'.json')).read_text())
        summary['status'] = 'completed'
        summary['attribution_status'] = {load: summary['profile'][load]['attribution']['device_status'] for load in LOADS}
        summary['limitations'] = [
            'Plain replay event/wall measurements are separate from profiler measurements.',
            'Continuous window retains the real generate loop but adds boundary events/synchronization and a Python observer.',
            'Single-step device samples include per-step event instrumentation; not isolated synchronized step latency.',
            'Host submit time overlaps device execution: never subtract or add it as an independent device cost.',
            'Kernel name classification is conservative; unresolved matrix kernels cannot establish GEMM versus Attention dominance.',
            'Graph kernel coverage cannot be proven from the presence of a few device events; retain the raw trace.',
            'No automatic gain percentage or priority is inferred when graph kernel visibility/semantics are incomplete.']
    except BaseException as exc:
        summary.update(status='failed', error=str(exc), traceback=traceback.format_exc())
        raise
    finally:
        write(out/'summary.json', summary)
        (out/'README.txt').write_text(
            'Read summary.json, combination/combination/benchmark/*/result.json, continuous-*/continuous.json, '
            'single-*/single.json, profile-*/profile.json and profile-*/decode.trace.kernels.csv.\n'
            'Raw traces and all process logs are included. Profiler cumulative times are not plain latency.\n'
            'If graph kernels are unavailable/ambiguous, attribution remains unresolved; report this rather than guessing.\n')
        set_run_permissions(out)
        with tarfile.open(str(out)+'.tar.gz', 'w:gz') as archive:
            archive.add(out, arcname=out.name)
        Path(str(out)+'.tar.gz').chmod(0o777)
        print('RESULT='+str(out), flush=True)
        print('ARCHIVE='+str(out)+'.tar.gz', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, default=Path('/public/home/xdzs2026_b0651/results')/
                   ('decode-current-'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')))
    main(p.parse_args().out.resolve())
