"""Shared experiment identity and completed-result selection for run_quant_suite.sh."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import platform
import uuid

ROOT = Path(__file__).resolve().parents[1]


# Include raw settings as well as effective thread counts after evaluator setup.
RUNTIME_ENV_PREFIXES = ('PROGEN_', 'HIP_', 'ROCR_', 'CUDA_', 'HSA_', 'ROCBLAS_',
                        'HIPBLAS_', 'PYTORCH_', 'TORCH_', 'OMP_', 'MKL_',
                        'OPENBLAS_', 'NUMEXPR_')


def runtime_environment(device='cuda:0'):
    snapshot = {'schema': 1, 'device_selection': device,
                'python': platform.python_version(), 'executable': sys.executable,
                'host': platform.node(),
                'environment': {k: v for k, v in os.environ.items()
                                if k.startswith(RUNTIME_ENV_PREFIXES)}}
    try:
        sys.path.insert(0, str(ROOT))
        import public_test
        public_test.configure_runtime()
        import torch
        selected = torch.device(device)
        if selected.type != 'cuda' or not torch.cuda.is_available() or not torch.version.hip:
            raise RuntimeError('HIP device unavailable')
        index = selected.index if selected.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(index)
        # A model name alone cannot identify two physical devices of the same model.
        physical_id = getattr(props, 'uuid', None) or getattr(props, 'pci_bus_id', None)
        snapshot.update(torch=str(torch.__version__), hip=str(torch.version.hip),
                        device_index=index, device_name=props.name,
                        architecture=getattr(props, 'gcnArchName', None),
                        physical_device=str(physical_id) if physical_id else None,
                        num_threads=torch.get_num_threads(),
                        num_interop_threads=torch.get_num_interop_threads(),
                        effective_threads={k: os.environ.get(k) for k in
                            ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
                             'NUMEXPR_NUM_THREADS')})
        snapshot['confirmed'] = bool(physical_id)
    except Exception as exc:
        snapshot.update(confirmed=False, error=f'{type(exc).__name__}: {exc}')
    return snapshot


def identity(scope, dtype, warmup, repeat, runtime):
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
                  runtime=runtime, source=digest.hexdigest(), submission=str(ROOT / 'quant_components'),
                  environment={k: v for k, v in os.environ.items() if k.startswith('PROGEN_')})
    if not runtime.get('confirmed'):
        # Unknown environments can produce fresh results, but can never hit old cache.
        params['unconfirmed_nonce'] = uuid.uuid4().hex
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
        scope, dtype, warmup, repeat, device, snapshot_path = args
        runtime = runtime_environment(device)
        Path(snapshot_path).write_text(json.dumps(runtime, sort_keys=True), encoding='utf-8')
        if not runtime.get('confirmed'):
            print('Runtime identity unconfirmed; collecting a fresh experiment.', file=sys.stderr)
        print(identity(scope, dtype, warmup, repeat, runtime))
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
