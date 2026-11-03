#!/usr/bin/env python3
"""Recheck this saved Q1 run using CPU/stdlib FP32 bytes and frozen thresholds."""
# Tensor reader reused from origin/feat/fp32-flash-attention@7cfa633:
# experiments/fp32_flash_attention/review_prescale.py (FloatStorage-only allowlist).
import argparse
import array
import collections
import hashlib
import io
import itertools
import json
import math
from pathlib import Path
import pickle
import statistics
import struct
import subprocess
import sys
import zipfile

class Tensor:

    def __init__(self, storage, offset, shape, stride, requires_grad, hooks):
        assert not requires_grad and (not hooks)
        assert len(shape) == len(stride) and all((n > 0 for n in shape))
        assert offset >= 0 and all((n >= 0 for n in stride))
        assert offset + sum(((n - 1) * st for n, st in zip(shape, stride))) < len(storage)
        self.storage, self.offset, self.shape, self.stride = (storage, offset, shape, stride)

    def value(self, index):
        return self.storage[self.offset + sum((i * s for i, s in zip(index, self.stride)))]

def load_tensors(path):
    """FloatStorage-only reader, bounded for full B8/K512 rather than tile dumps."""
    with zipfile.ZipFile(path) as archive:
        prefixes = [n.rsplit('/', 1)[0] for n in archive.namelist() if n.endswith('/data.pkl')]
        assert len(prefixes) == 1
        prefix = prefixes[0]
        assert archive.read(prefix + '/byteorder') == b'little'
        cache = {}

        class Reader(pickle.Unpickler):

            def find_class(self, module, name):
                if (module, name) == ('torch._utils', '_rebuild_tensor_v2'):
                    return Tensor
                if (module, name) == ('torch', 'FloatStorage'):
                    return 'f32-storage'
                if (module, name) == ('collections', 'OrderedDict'):
                    return collections.OrderedDict
                raise pickle.UnpicklingError('Unapproved global ' + module + '.' + name)

            def persistent_load(self, pid):
                kind, dtype, key, location, count = pid
                assert kind == 'storage' and dtype == 'f32-storage' and (location == 'cpu')
                assert isinstance(key, str) and key.isdigit() and (0 < count <= 8000000)
                if key not in cache:
                    info = archive.getinfo(prefix + '/data/' + key)
                    assert info.file_size == 4 * count
                    storage = array.array('f')
                    storage.frombytes(archive.read(info))
                    if sys.byteorder != 'little':
                        storage.byteswap()
                    assert storage.itemsize == 4 and len(storage) == count
                    cache[key] = storage
                assert len(cache[key]) == count
                return cache[key]
        return Reader(io.BytesIO(archive.read(prefix + '/data.pkl'))).load()

def values(tensor):
    result = [tensor.value(index) for index in itertools.product(*(range(n) for n in tensor.shape))]
    assert all((math.isfinite(value) for value in result))
    return result

def bits(numbers):
    return struct.pack('<' + str(len(numbers)) + 'f', *numbers)


def review(session, repo):
    read = lambda name: json.loads((session / name).read_text())
    identity = read('identity.json')
    source_checks = []
    for name, expected in identity['sources'].items():
        archived = session / 'source' / name
        executed = subprocess.check_output(['git', '-C', str(repo), 'show', identity['commit'] + ':' + name])
        if hashlib.sha256(archived.read_bytes()).hexdigest() != expected:
            raise ValueError('Archived source mismatch ' + name)
        if hashlib.sha256(executed).hexdigest() != expected:
            raise ValueError('Execution commit mismatch ' + name)
        source_checks.append(name)
    kernel = read('operator/kernel-runtime.json')
    module = session / 'cache/extensions' / Path(kernel['path']).parent.name / Path(kernel['path']).name
    if hashlib.sha256(module.read_bytes()).hexdigest() != kernel['sha256']:
        raise ValueError('Actual loaded attention binary mismatch')
    rows = read('operator/numerical.json')
    legacy = [dict(kind='legacy-decode', batch=b, capacity=n, fixture=f)
              for b in (1, 4, 8)
              for n in ((32, 33, 64, 128, 256, 512, 513, 544, 575) if b == 4
                        else (32, 33, 64, 128, 256, 512, 513, 544))
              for f in ('gaussian_20261101', 'gaussian_20261102', 'zero_qk', 'near_uniform', 'large_logits')]
    fixed = [dict(kind='fixed-capacity-poison', batch=b, capacity=576, length=n, holes=holes)
             for b in (1, 4, 8) for n in (1, 33, 255, 513, 575, 576) for holes in (False, True)]
    graph = [dict(kind='graph-replay', batch=b, capacity=cap, request=i, length=n)
             for b, cap in ((1, 288), (8, 288), (4, 544), (4, 576))
             for i, n in enumerate((1, 32, cap // 2, cap - 1, cap, 32))]
    if [r['label'] for r in rows] != legacy + fixed + graph:
        raise ValueError('Numerical case coverage/order differs from frozen execution')
    verified = []
    total_values = 0
    for row in rows:
        tensors = load_tensors(session / 'operator' / row['raw'])
        if set(tensors) != {'reference', 'output', 'repeat'}:
            raise ValueError('Unexpected tensor fields')
        ref, out, repeat = [values(tensors[n]) for n in ('reference', 'output', 'repeat')]
        if any(tensors[n].shape != tensors['reference'].shape for n in tensors):
            raise ValueError('Tensor shapes differ')
        if bits(out) != bits(repeat):
            raise ValueError('Saved repeat output differs')
        errors = [abs(x - y) for x, y in zip(out, ref)]
        tolerance = [5e-5 + 5e-5 * abs(x) for x in ref]
        ratio = max(e / t for e, t in zip(errors, tolerance))
        rms = math.sqrt(math.fsum(e * e for e in errors) / len(errors))
        bound = 1e-5 * max(1, math.sqrt(math.fsum(x * x for x in ref) / len(ref)))
        if ratio > 1 or rms > bound:
            raise ValueError('Frozen numerical gate failed ' + row['raw'])
        for name in ('passed', 'finite', 'repeat_equal', 'inputs_unchanged', 'shape_dtype_layout'):
            if row[name] is not True:
                raise ValueError('Recorded device check failed ' + name)
        measured = dict(max_abs=max(errors), rms=rms, rms_bound=bound, max_tolerance_ratio=ratio)
        for name, value in measured.items():
            if not math.isclose(value, row[name], rel_tol=1e-12, abs_tol=1e-18):
                raise ValueError('Saved metric differs ' + row['raw'] + ' ' + name)
        verified.append(dict(label=row['label'], raw=row['raw'], values=len(ref),
                             bitwise_reference_match=bits(out) == bits(ref), **measured))
        total_values += len(ref)
    graphs = read('operator/graph.json')
    expected_graphs = [dict(batch=r['batch'], capacity=r['capacity'], length=r['length'], stable_pointers=True)
                       for r in graph]
    if graphs != expected_graphs:
        raise ValueError('Graph replay coverage/pointers differ')
    timings = read('operator/local-timings.json')
    if [(r['batch'], r['kv']) for r in timings] != [(1, 33), (1, 544)]:
        raise ValueError('Expected exactly the two shapes before first failing local screen')
    performance = []
    for row in timings:
        a, b = row['device_us']['A'], row['device_us']['B']
        if any(len(row[field][side]) != 2 for field in ('device_us', 'synchronized_wall_us') for side in ('A', 'B')):
            raise ValueError('Incomplete raw timing samples')
        if any(not math.isfinite(t) or t <= 0 for field in ('device_us', 'synchronized_wall_us')
               for side in ('A', 'B') for t in row[field][side]):
            raise ValueError('Invalid timing sample')
        reduction = 100 * (1 - statistics.mean(b) / statistics.mean(a))
        if not math.isclose(reduction, row['reduction_percent'], abs_tol=1e-12):
            raise ValueError('Recorded local timing reduction differs')
        performance.append(dict(batch=row['batch'], kv=row['kv'], control_mean_us=statistics.mean(a),
                                candidate_mean_us=statistics.mean(b), reduction_percent=reduction,
                                candidate_over_control=statistics.mean(b) / statistics.mean(a),
                                raw_device_us=row['device_us'], raw_wall_us=row['synchronized_wall_us']))
    state = read('review.json')
    if (performance[0]['reduction_percent'] <= -1 or performance[1]['reduction_percent'] > -1
            or state['decision'] != 'NO_GAIN' or state['stage'] != 'operator'
            or state['formal_abba'] != 'NOT_RUN' or len(state['processes']) != 1
            or state['processes'][0]['exit_code'] != 1):
        raise ValueError('First-failure stop policy differs')
    if any((session / n).exists() for n in ('tokens-A', 'tokens-B', 'screen-A', 'screen-B', 'A1', 'B1', 'B2', 'A2')):
        raise ValueError('Model stages started after failed local screen')
    return dict(decision='NO_GAIN', execution_sha=identity['commit'], source_files_verified=len(source_checks),
                loaded_attention_binary_sha256=kernel['sha256'],
                numerical=dict(cases=len(verified), output_values=total_values, all_passed=True,
                               bitwise_reference_cases=sum(r['bitwise_reference_match'] for r in verified),
                               max_abs=max(r['max_abs'] for r in verified), max_rms=max(r['rms'] for r in verified),
                               max_tolerance_ratio=max(r['max_tolerance_ratio'] for r in verified),
                               worst_abs=max(verified, key=lambda r:r['max_abs']),
                               worst_tolerance_ratio=max(verified, key=lambda r:r['max_tolerance_ratio']),
                               cases_detail=verified),
                graph=dict(requests=len(graphs), stable_pointers=True), local_performance=performance,
                model_tokens='NOT_RUN', full_model_graph='NOT_RUN', full_model_performance='NOT_RUN',
                formal_abba='NOT_RUN', kernel_count='NOT_RUN_AFTER_LOCAL_STOP',
                input_immutability='Device-recorded checks only. Full successful-case Q/K/V snapshots were not saved.',
                review_method='CPU standard library. FP32 output bytes decoded with existing allowlisted reader. No device execution.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('session', type=Path)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = review(args.session.resolve(), args.repo.resolve())
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'numerical'}, indent=2))
    print('NUMERIC', json.dumps({k:v for k,v in result['numerical'].items() if k != 'cases_detail'}, indent=2))
