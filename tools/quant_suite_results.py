"""Shared experiment identity and completed-result selection for run_quant_suite.sh."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def identity(scope, dtype, warmup, repeat):
    warmup, repeat = int(warmup), int(repeat)
    if warmup < 0 or repeat < 1:
        raise ValueError('warmup must be nonnegative and repeat must be positive')
    # Hash tracked executable sources and workload data, including local edits.
    paths = subprocess.check_output(['git', 'ls-files', '-z'], cwd=ROOT).decode().split('\0')
    digest = hashlib.sha256()
    for name in sorted(p for p in paths if p.endswith(('.py', '.sh', '.json'))):
        digest.update(name.encode())
        digest.update(b'\0')
        digest.update((ROOT / name).read_bytes())
    params = dict(scope=scope, dtype=dtype, warmup=warmup, repeat=repeat,
                  source=digest.hexdigest(), submission=str(ROOT / 'quant_components'),
                  environment={k: v for k, v in os.environ.items() if k.startswith('PROGEN_')})
    params['environment'].update(PROGEN_QUANT_SCOPE=scope, PROGEN_QUANT_DTYPE=dtype)
    return hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()


def latest(root, experiment):
    expected = {str(load['id']) for load in json.loads(
        (ROOT / 'public_test_data/public_cases.json').read_text(encoding='utf-8'))['loads']}
    valid = []
    for path in Path(root).glob('*/result.json'):
        try:
            data = json.loads(path.read_text(encoding='utf-8'))
            loads = data['loads']
            if (data.get('status') != 'completed' or data.get('quant_suite_id') != experiment
                    or {str(load['load_id']) for load in loads} != expected
                    or len(loads) != len(expected)
                    or not all(len(load['runs']) == data['repeat_per_load'] for load in loads)
                    or data['repeat_per_load'] < 1):
                continue
            # Validate the fields used by summary before accepting a cached result.
            for load in loads:
                for run in load['runs']:
                    float(run['time_s'])
                    float(run['consistency_rate'])
            valid.append((data.get('finished_utc') or '', str(path), data))
        except (ValueError, KeyError, TypeError, OSError):
            continue
    return max(valid, key=lambda item: item[:2]) if valid else None


def main():
    command, *args = sys.argv[1:]
    if command == 'identity':
        print(identity(*args))
    elif command == 'find':
        found = latest(*args)
        if not found:
            return 1
        print(found[1])
    elif command == 'summary':
        root, manifest = args
        print('%-16s %-20s %10s %8s' % ('config', 'load', 'avg_s', 'acc'))
        missing = False
        for line in Path(manifest).read_text().splitlines():
            name, experiment = line.split()
            found = latest(Path(root) / name, experiment)
            if found is None:
                print(f'{name}: no matching completed result')
                missing = True
                continue
            print(f'{name}: {found[1]}')
            for load in found[2]['loads']:
                runs = load['runs']
                avg = sum(float(r['time_s']) for r in runs) / len(runs)
                acc = min(float(r['consistency_rate']) for r in runs) * 100
                print('%-16s %-20s %10.4f %7.2f%%' % (name, load['load_id'], avg, acc))
        return int(missing)
    else:
        raise ValueError(f'unknown command: {command}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
