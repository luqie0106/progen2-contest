"""Audit a returned propagation archive offline; no torch/device access."""
import argparse
from collections import Counter
from itertools import product
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from residual_add_experiment.nan_probe import VALUES


def digest(value):
    return hashlib.sha256(value).hexdigest()


def nan(v):
    return v & 0x7f800000 == 0x7f800000 and bool(v & 0x007fffff)


def select_nan(left, right, numeric, prefer_right):
    choices = (right, left) if prefer_right else (left, right)
    return next((v | 0x00400000 for v in choices if nan(v)), numeric)


def analyze(path):
    with tarfile.open(path) as archive:
        def read(suffix):
            entries = [m for m in archive.getmembers() if m.isfile() and m.name.endswith(suffix)]
            if len(entries) != 1:
                raise ValueError('Missing/ambiguous member: ' + suffix)
            return archive.extractfile(entries[0]).read()
        result = json.loads(read('/result/result.json'))
        if result['status'] != 'completed' or result['mode'] != 'nan-propagation':
            raise ValueError('Probe incomplete or wrong mode')
        raw_matrix = read('/result/matrix.json')
        if digest(raw_matrix) != result['matrix_sha256']:
            raise ValueError('Matrix hash mismatch')
        rows = json.loads(raw_matrix)
        if result['case_count'] != 4096 or result['values_hex'] != [f'{v:08x}' for v in VALUES]:
            raise ValueError('Matrix identity mismatch')
        expected = list(product(VALUES, repeat=3))
        observed = [tuple(int(row[k], 16) for k in ('a', 'm', 'x')) for row in rows]
        if observed != expected or [row['case_index'] for row in rows] != list(range(4096)):
            raise ValueError('Missing, reordered or duplicated matrix cases')
        for filename, sha in result['artifact_gate']['files_sha256'].items():
            if Path(filename).name != filename or digest(read('/compiled/' + filename)) != sha:
                raise ValueError('Artifact hash mismatch')
        for filename, sha in result['provenance']['source_sha256'].items():
            blob = subprocess.check_output(['git', 'show', result['provenance']['commit'] + ':' + filename], cwd=ROOT)
            if digest(blob) != sha:
                raise ValueError('Recorded source differs from Git: ' + filename)
        chunks = result['chunks']
        if [(c['begin'], c['valid_cases']) for c in chunks] != [(0, 1536), (1536, 1536), (3072, 1024)]:
            raise ValueError('Unexpected chunk coverage')
        if any(len(c['repeat_checks']) != 2 or not all(metric['bitwise_equal'] for repeat in c['repeat_checks']
                                                      for metric in repeat.values()) for c in chunks):
            raise ValueError('Missing three-run repeatability evidence')
        trace = read('/result/identity.trace.json')
        if digest(trace) != result['identity_trace']['sha256']:
            raise ValueError('Trace hash mismatch')
        kernel_names = [e['name'] for e in json.loads(trace)['traceEvents'] if e.get('cat') == 'kernel']
        if kernel_names != result['identity_trace']['kernel_names'] or len(kernel_names) != 3:
            raise ValueError('Identity trace kernel records mismatch')
        mismatches = [r for r in rows if r['candidate_y'] != r['native_y']]
        if len(mismatches) != result['candidate_mismatches']:
            raise ValueError('Aggregate mismatch count disagrees with matrix')
        if any(r['candidate_equal'] != (r['candidate_y'] == r['native_y']) for r in rows):
            raise ValueError('Row equality field mismatch')
        rule_checks = {}
        for name, l, r, out in [('native_first', 'a', 'm', 'native_t'),
                                 ('native_final', 'native_t', 'x', 'native_y'),
                                 ('swapped_first', 'm', 'a', 'swapped_t'),
                                 ('swapped_final', 'x', 'native_t', 'swapped_final_y')]:
            applicable = [v for v in rows if nan(int(v[l], 16)) or nan(int(v[r], 16))]
            rule_checks[name] = {'applicable_rows': len(applicable), 'right_nan_preference_exceptions': sum(
                select_nan(int(v[l], 16), int(v[r], 16), 0, True) != int(v[out], 16) for v in applicable)}
        candidate_exceptions = 0
        right_exceptions = 0
        for row in rows:
            a, m, x = (int(row[k], 16) for k in ('a', 'm', 'x'))
            # Native t supplies numeric/invalid-add result ONLY where neither input is NaN.
            # This is an empirical consistency model, not a new Kernel or universal proof.
            t = select_nan(a, m, int(row['native_t'], 16), False)
            y = select_nan(t, x, int(row['native_y'], 16), False)
            candidate_exceptions += y != int(row['candidate_y'], 16)
            rt = select_nan(a, m, int(row['native_t'], 16), True)
            ry = select_nan(rt, x, int(row['native_y'], 16), True)
            right_exceptions += ry != int(row['candidate_y'], 16)
        finite = [r for r in rows if all(int(r[k], 16) & 0x7f800000 != 0x7f800000 for k in ('a', 'm', 'x'))]
        mismatch_types = Counter('NaN sign only' if int(r['candidate_y'], 16) ^ int(r['native_y'], 16) == 0x80000000
                                 else 'NaN payload differs (sign may also differ)' for r in mismatches)
        if any(not nan(int(r['candidate_y'], 16)) or not nan(int(r['native_y'], 16)) for r in mismatches):
            raise ValueError('Unexpected non-NaN mismatch')
        edge_checks = result.get('edge_checks', {})
        return {'archive_sha256': digest(Path(path).read_bytes()), 'run_commit': result['provenance']['commit'],
                'variant': result.get('variant', 'original'), 'edge_checks': edge_checks,
                'verified_source_files': len(result['provenance']['source_sha256']), 'verified_artifacts': 6,
                'matrix_rows': len(rows), 'all_paths_repeated_three_times': True,
                'artifact_gate_passed': result['artifact_gate']['passed'], 'identity_kernel_names': kernel_names,
                'candidate_mismatches': len(mismatches), 'mismatch_types': dict(mismatch_types),
                'all_finite_input_cases': len(finite), 'finite_input_mismatches': sum(not r['candidate_equal'] for r in finite),
                'native_right_preference_checks': rule_checks,
                'candidate_two_stage_left_preference_exceptions': candidate_exceptions,
                'candidate_two_stage_right_preference_exceptions': right_exceptions,
                'swapped_first_y_mismatches': sum(r['swapped_first_y'] != r['native_y'] for r in rows),
                'swapped_final_y_mismatches': sum(r['swapped_final_y'] != r['native_y'] for r in rows),
                'examples': mismatches[:4], 'decision': ('NEED MORE EVIDENCE: matrix/edge gates passed; no timing or token acceptance' if
                    not mismatches and result['artifact_gate']['passed'] and len(edge_checks) == 3 and
                    all(v['bitwise_equal'] for v in edge_checks.values()) else 'NO-GO for current candidate timing'),
                'limit': 'Observed 16-value domain, one shape/alignment/build; propagation rule is empirical, not universal.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--artifact-out', type=Path, help='Optionally reassess verified original IR into a new directory')
    args = parser.parse_args()
    result = analyze(args.archive)
    if args.artifact_out is not None:
        from residual_add_experiment.run import artifacts
        args.artifact_out.mkdir(parents=True, exist_ok=False)
        with tarfile.open(args.archive) as archive:
            def read(suffix):
                members = [m for m in archive.getmembers() if m.isfile() and m.name.endswith('/compiled/' + suffix)]
                if len(members) != 1:
                    raise ValueError('Ambiguous artifact')
                return archive.extractfile(members[0]).read()
            metadata = json.loads(read('metadata.json'))
            asm = {k: read('kernel.' + k).decode() for k in ('llir', 'amdgcn')}
        gate = artifacts(SimpleNamespace(metadata=metadata, asm=asm), args.artifact_out, result['variant'])
        result['offline_artifact_reassessment'] = gate
        result['original_gate_preserved'] = True
        if (gate['passed'] and result['candidate_mismatches'] == 0 and len(result['edge_checks']) == 3 and
                all(v['bitwise_equal'] for v in result['edge_checks'].values())):
            result['decision'] = 'NEED MORE EVIDENCE: matrix/edge and reassessed artifacts pass; no timing/token acceptance'
    with args.out.open('x', encoding='utf-8') as f:
        json.dump(result, f, indent=2)
        f.write('\n')
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
