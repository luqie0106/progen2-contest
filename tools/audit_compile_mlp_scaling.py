#!/usr/bin/env python3
"""Read one saved run, summarize scaling, and hash the exact evidence. No Torch."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import re
import statistics


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def only(root, pattern):
    matches = sorted(root.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f'Expected exactly one {pattern} in {root}, found {len(matches)}')
    return matches[0]


def audit(root):
    root = root.resolve()
    evidence = {}

    def record(path):
        rel = path.relative_to(root).as_posix()
        evidence[rel] = dict(sha256=digest(path), bytes=path.stat().st_size)
        return rel

    def read(path):
        record(path)
        data = json.loads(path.read_text())
        if 'git_commit' in data and data['git_commit'] != commit:
            raise ValueError(f'Commit mismatch in {path}')
        return data

    for name in ('commit.txt', 'configuration.txt', 'baseline.log', 'benchmark.log',
                 'diagnostic.log', 'profile.log', 'scope.log'):
        record(root / name)
    commit = (root / 'commit.txt').read_text().strip()
    bpath = only(root, 'bench/baseline/*/result.json')
    cpath = only(root, 'bench/compile-mlp/*/result.json')
    baseline, compiled = read(bpath), read(cpath)
    if any(d['git_commit'] != commit or d['status'] != 'completed' for d in (baseline, compiled)):
        raise ValueError('Benchmark status/commit does not match the selected completed run')
    if [r['load_id'] for r in baseline['loads']] != [r['load_id'] for r in compiled['loads']]:
        raise ValueError('Benchmark load order differs')
    loads = []
    for b, c in zip(baseline['loads'], compiled['loads']):
        row = dict(load_id=b['load_id'], batch=b['batch_size'], prefix_tokens=b['prefix_tokens'],
                   new_tokens=b['new_tokens'])
        for key in ('batch_size', 'prefix_tokens', 'new_tokens'):
            if b[key] != c[key]:
                raise ValueError(f'Benchmark workload differs: {key}')
        for name, load in (('baseline', b), ('compile_mlp', c)):
            times = [r['time_s'] for r in load['runs']]
            mean = statistics.mean(times)
            row[name] = dict(times_s=times, mean_s=mean, min_s=min(times), max_s=max(times),
                             sample_cv_pct=statistics.stdev(times) / mean * 100,
                             output_tokens_per_s=b['batch_size'] * b['new_tokens'] / mean,
                             same_total=[[r['same'], r['total']] for r in load['runs']])
        row['elapsed_change_pct'] = (row['compile_mlp']['mean_s'] / row['baseline']['mean_s'] - 1) * 100
        row['delta_us_per_generated_step_per_layer_27'] = (
            row['compile_mlp']['mean_s'] - row['baseline']['mean_s']) * 1e6 / (27 * b['new_tokens'])
        row['normalization_note'] = 'Arithmetic normalization only; includes prefill, not measured MLP self latency.'
        loads.append(row)
    backend = read(root / 'benchmark-backend.json')
    diagnostic = read(root / 'diagnostic.json')
    ppath = only(root, 'profile/*/metadata.json')
    profile = read(ppath)
    read(root / 'profile-backend.json')
    read(root / 'diagnostic-backend.json')
    read(root / 'scope.json')
    ops_path = only(root, 'profile/*/load1_b1_l32_g256.csv')
    record(ops_path)
    record(only(root, 'profile/*/load1_b1_l32_g256.device.csv'))
    with ops_path.open() as stream:
        ops = {r['name']: r for r in csv.DictReader(stream)}
    # Keep a complete list: this directory also contains scope-probe kernels,
    # and a matching shape alone cannot prove which wrapper the Benchmark used.
    groups = {}
    wrappers = []
    for path in sorted((root / 'cache/inductor').rglob('*.py')):
        source = path.read_text(errors='replace')
        start = source.find('def call(args):')
        if start < 0 or 'extern_kernels.addmm' not in source:
            continue
        end = source.find('def benchmark_compiled_module', start)
        body = source[start:end if end >= 0 else len(source)]
        signature = [line.strip() for line in body.splitlines() if 'assert_size_stride' in line]
        hints = re.findall(r'size_hints=\[([^]]+)\]', source)
        rel = record(path)
        info = dict(file=rel, call_start_line=source[:start].count('\n') + 1,
                    addmm_calls=body.count('extern_kernels.addmm('),
                    allocations=body.count('empty_strided_cuda('),
                    explicit_copy_calls=body.count('copy_(') + body.count('.contiguous('),
                    triton_load_sites=source.count('tl.load('), triton_store_sites=source.count('tl.store('),
                    in_place_gelu='buf1 = reinterpret_tensor(buf0' in body and '.run(buf1,' in body)
        wrappers.append(info)
        key = (tuple(signature), tuple(hints))
        if key not in groups:
            groups[key] = dict(shape_stride_assertions=signature, size_hints=hints,
                               representative=info, files=[])
        groups[key]['files'].append(rel)
    result = dict(schema_version=1, run_folder=root.name, local_evidence_root=str(root),
                  server_evidence_root=f'/root/progen2-contest/data/{root.name}',
                  git_commit=commit, settings=backend['settings'], loads=loads,
                  benchmark_files=dict(baseline=bpath.relative_to(root).as_posix(),
                                       compile_mlp=cpath.relative_to(root).as_posix()),
                  compile_summary=dict(entrypoints=backend.get('compiler_entrypoints'),
                                       backend_invocations=backend['backend_invocations'],
                                       backend_compile_s=backend['backend_compile_s'],
                                       retained_frame_metrics=len(backend.get('frame_compilation_metrics') or [])),
                  diagnostic_reuse=[dict(load_id=r['load_id'], reuse_mean_s=r.get('reuse_mean_s'),
                                         reuse_no_new_compilation=r.get('reuse_had_no_new_compilation'))
                                    for r in diagnostic['loads']],
                  profile_options=profile['options'], profile_loads=profile['loads'],
                  profile_cpu_rows={k: ops[k] for k in ('TorchDynamo Cache Lookup', 'Torch-Compiled Region')},
                  generated_wrapper_count=len(wrappers), kernel_variants=list(groups.values()),
                  generated_wrapper_inventory=wrappers, evidence=evidence,
                  limits=['Memory allocation is not DRAM traffic.',
                          'The profile covers B1 only; no B8 bandwidth counters or trace.',
                          'Disk cache spans multiple processes; wrapper-to-Benchmark mapping is unproven.',
                          'CPU profiler self times include diagnostic overhead and are not normal-run costs.',
                          'Frame metrics are bounded; backend_events is the invocation inventory.'])
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('run', type=Path)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    result = audit(args.run)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n')
    print(f"Audited {len(result['evidence'])} files, {result['generated_wrapper_count']} wrappers: {args.output}")


if __name__ == '__main__':
    main()
