set -eu
cd /root/progen2-contest
persistent_repo=$(pwd -P)
case "$persistent_repo" in
  /public/home/xdzs2026_b0651/*) ;;
  *) echo 'STOP: repository is outside persistent home'; exit 1 ;;
esac
mkdir -p data/fp32-flash-attention
artifact_root=$(cd data/fp32-flash-attention && pwd -P)
case "$artifact_root" in
  /public/home/xdzs2026_b0651/*) ;;
  *) echo 'STOP: output directory is outside persistent home'; exit 1 ;;
esac
collector_dir=$(mktemp -d "$artifact_root/collector.XXXXXXXX")
cat > "$collector_dir/collect_readonly.py" <<'FP32_FLASH_READONLY_PY'
#!/usr/bin/env python3
"""Collect source evidence only: no framework imports, GPU work or git changes."""
import argparse
import datetime
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tarfile
import tempfile


def run(argv, cwd):
    try:
        p = subprocess.run(argv, cwd=cwd, text=True, stdout=subprocess.PIPE,
                           stderr=subprocess.PIPE, timeout=20)
        return dict(argv=argv, returncode=p.returncode, stdout=p.stdout, stderr=p.stderr)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(argv=argv, error=str(exc))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path('/root/progen2-contest'))
    args = parser.parse_args()
    repo = args.repo.resolve(strict=True)
    persistent = Path('/public/home/xdzs2026_b0651').resolve(strict=True)
    if not repo.is_relative_to(persistent):
        parser.error('Repository must resolve inside /public/home/xdzs2026_b0651')
    root = repo / 'data/fp32-flash-attention'
    if not root.parent.resolve().is_relative_to(persistent):
        parser.error('data symlink leaves persistent home')
    root.mkdir(parents=True, exist_ok=True)
    if not root.resolve().is_relative_to(persistent):
        parser.error('Output symlink leaves persistent home')
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = Path(tempfile.mkdtemp(prefix=stamp + '-readonly-', dir=root))
    records = []

    def save(name, value):
        (out / name).write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')

    def copy(source, label):
        source = Path(source)
        item = dict(source=str(source), artifact='sources/' + label)
        try:
            payload = source.read_bytes()
            destination = out / item['artifact']
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(payload)
            item.update(bytes=len(payload), sha256=hashlib.sha256(payload).hexdigest())
        except OSError as exc:
            item['error'] = str(exc)
        records.append(item)

    # Read-only system probes. Never execute a benchmark, import torch/triton,
    # initialize a GPU context, inspect secrets, or kill another process.
    probes = [
        ['git', 'rev-parse', 'HEAD'], ['git', 'branch', '--show-current'],
        ['git', 'status', '--porcelain=v1', '--untracked-files=all'],
        ['git', 'rev-parse', 'integration/fp32-optimized'],
        ['ps', '-eo', 'pid,ppid,user,stat,etime,args'],
        ['rocm-smi'], ['rocm-smi', '--showpids'],
    ]
    results = [run(command, repo) for command in probes]
    save('probes.json', results)
    processes = results[4].get('stdout', '')
    candidates = [line for line in processes.splitlines()
                  if any(word in line.lower() for word in
                         ('benchmark', 'profiler', 'profile_inference', 'abba',
                          'python', 'rocprof', 'hipcc', 'triton'))
                  and 'collect_readonly.py' not in line]
    save('resource_review.json', dict(
        candidate_processes=candidates,
        gpu_idle_confirmed=False,
        decision='INCOMPLETE: human review required before any DCU experiment',
        note='Process names cannot prove GPU ownership or exclude other users/jobs. '
             'No GPU computation was requested by this collector.'))

    packages = {}
    for package, folder, filenames in [
        ('flash-attn', 'flash_attn', ['flash_attn_triton.py',
            'flash_attn_triton_interface.py', 'flash_attn_interface.py', '__init__.py']),
        ('triton', 'triton', ['__init__.py', 'language/core.py', 'language/semantic.py',
            'backends/amd/compiler.py', 'backends/nvidia/compiler.py']),
        ('torch', 'torch', ['version.py', 'nn/functional.py', 'nn/attention/__init__.py']),
    ]:
        try:
            dist = importlib.metadata.distribution(package)
            packages[package] = dict(version=dist.version, root=str(dist.locate_file('')))
            for filename in filenames:
                copy(dist.locate_file(folder + '/' + filename), folder + '/' + filename)
        except importlib.metadata.PackageNotFoundError as exc:
            packages[package] = dict(error=str(exc))
    # Explicit paths preserve evidence if vendor distribution metadata is missing.
    for filename in ['flash_attn_triton.py', 'flash_attn_triton_interface.py',
                     'flash_attn_interface.py']:
        copy('/opt/conda/lib/python3.10/site-packages/flash_attn/' + filename,
             'explicit-opt-conda/flash_attn/' + filename)

    for filename in [
        'attention_core/core.py', 'attention_core/solution.py',
        'qkv_fp32_optimized/core.py', 'qkv_fp32_optimized/solution.py',
        'attention_rope_layout/core.py', 'attention_rope_layout/kernel.py',
        'attention_rope_layout/solution.py', 'rope_fp32_fused_mlp/solution.py',
        'rope_fp32_fused/core.py', 'rope_fp32_fused/solution.py',
        'rope_expanded/solution.py', 'rope_cache/core.py', 'rope_cache/solution.py',
        'baseline/solution.py', 'benchmark.py', 'public_test.py',
        'progen2/models/progen/modeling_progen.py',
        'progen2/models/progen/configuration_progen.py',
        'progen2/checkpoints/progen2-medium/config.json',
    ]:
        copy(repo / filename, 'repo/' + filename)
    for filename in ['/opt/rocm/.info/version', '/opt/rocm/.info/version-dev',
                     '/opt/dtk/VERSION', '/opt/dtk/version']:
        if Path(filename).is_file():
            copy(filename, 'environment/' + filename.lstrip('/').replace('/', '__'))
    copy(__file__, 'collector/collect_readonly.py')
    save('environment.json', dict(
        python=sys.version, executable=sys.executable, platform=platform.platform(),
        packages=packages, repo=str(repo), utc=stamp,
        environment={k: v for k, v in os.environ.items() if k.startswith('PROGEN_') or k in (
            'HIP_VISIBLE_DEVICES', 'ROCR_VISIBLE_DEVICES', 'CUDA_VISIBLE_DEVICES',
            'TRITON_CACHE_DIR', 'TORCH_EXTENSIONS_DIR', 'PYTORCH_TUNABLEOP_ENABLED')},
        scope='Read-only evidence; actual QKV tensors/scale/default dtype not observed.'))
    save('sources.json', records)
    save('manifest.json', [dict(path=str(p.relative_to(out)), bytes=p.stat().st_size,
        sha256=hashlib.sha256(p.read_bytes()).hexdigest())
        for p in sorted(out.rglob('*')) if p.is_file()])
    archive = out.with_suffix('.tar.gz')
    with archive.open('xb') as stream:
        with tarfile.open(fileobj=stream, mode='w:gz') as tar:
            tar.add(out, arcname=out.name)
    print('STATUS=INCOMPLETE (source collection only)')
    print('DIRECTORY=' + str(out))
    print('ARCHIVE=' + str(archive))
    print('ARCHIVE_SHA256=' + hashlib.sha256(archive.read_bytes()).hexdigest())
    print('SOURCE_FILES=' + str(sum('sha256' in item for item in records)))
    print('MISSING_SOURCE_FILES=' + str(sum('error' in item for item in records)))
    print('CANDIDATE_PROCESSES=' + str(len(candidates)))


if __name__ == '__main__':
    main()
FP32_FLASH_READONLY_PY
/opt/conda/bin/python -B "$collector_dir/collect_readonly.py" --repo "$persistent_repo"
