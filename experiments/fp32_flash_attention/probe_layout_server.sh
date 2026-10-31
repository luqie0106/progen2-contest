set -eu
cd /root/progen2-contest
repo_path=$(pwd -P)
case "$repo_path" in
  /public/home/xdzs2026_b0651/*) ;;
  *) echo 'STOP: repository is outside persistent home'; exit 1 ;;
esac
artifact_root=$(cd data/fp32-flash-attention && pwd -P)
case "$artifact_root" in
  /public/home/xdzs2026_b0651/*) ;;
  *) echo 'STOP: artifacts are outside persistent home'; exit 1 ;;
esac
probe_dir=$(mktemp -d "$artifact_root/layout-probe.XXXXXXXX")
cat > "$probe_dir/probe_layout.py" <<'FP32_LAYOUT_PROBE_PY'
#!/usr/bin/env python3
"""Observe one isolated integrated Attention instance; never load the full model."""
import argparse
import contextlib
import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import traceback
from types import MethodType

# Filled from reviewed source; refuse source drift rather than patching it.
EXPECTED = {'progen2/models/progen/modeling_progen.py': '34fc2e84dae2d8558c0acc3bcbb0bcc7a7420cce885de6ddb780e3e57ecb5e10', 'progen2/models/progen/configuration_progen.py': 'a366655a755ebbb11861bcba58a7b3f719c0ec43d7c9a729a44869d17942bd7e', 'progen2/checkpoints/progen2-medium/config.json': '47b1053ce3bcf31e58566330b07c6cae8c75a9e532cae68a695d7126cc61d9c8', 'progen2/tokenizer.json': 'e56176ef2390f7a0ec29930aaa41983406085e026cb6f99f8a6e180b3b3a56bc', 'public_test_data/public_cases.json': '6c3f2f7a41a17ecd1231a37e056fc5f2471ce89fbbdd90750fc41d91bfb4e8c2', 'qkv_fp32_optimized/core.py': '67e506af24400ce210d132a5cb76da3d3545abc77240b21799b7ca36ca61c6b2', 'qkv_grouped/core.py': '8f0678e645a23f41b703337548dd90161a91a57eeecc1478afa9a235825285fe', 'attention_rope_layout/core.py': '0b77513066c50a81dd703500fe0d8fb0c3dc982e60fcb61d9761ada9f890058e', 'attention_rope_layout/kernel.py': 'd4aef489734f454804fa8ce9febef9c65e6253dcd775aef2544c71158ccf0c2b', 'attention_core/core.py': 'e5196fdc3b6ae009de72c899ab09f568236ac67a970432cf42eb6ad79bdb093d', 'rope_cache/core.py': 'ee23cf291161e1cb6ac3dd2b443edca95a5f82e7e9742c9b8d12c24b85a41f83', 'rope_fp32_fused/core.py': 'f43e34ccff2116bb39c1924945671da6420c0f3db3b356f61ee886a2f20581ec', 'rope_expanded/core.py': '02a6d5df1f38cbc72ac27fe2c2cd5d18b8c8793248f6cc8fbbb8fa6b1b6f6297'}


def command(argv, cwd):
    try:
        p = subprocess.run(argv, cwd=cwd, capture_output=True, text=True, timeout=20)
        return dict(argv=argv, returncode=p.returncode, stdout=p.stdout, stderr=p.stderr)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return dict(argv=argv, error=str(exc))


def write(out, name, data):
    (out / name).write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def scan_device_handles(proc=Path('/proc')):
    """Read visible Linux process handles without fuser or driver-node assumptions."""
    result = dict(method='proc-fd', scope='visible process namespace only',
                  inspected_pids=[], exited_pids=[], devices=[], blockers=[], errors=[])
    try:
        processes = sorted(p for p in proc.iterdir() if p.name.isdigit())
    except OSError as exc:
        result['errors'].append(dict(path=str(proc), error=str(exc)))
        return result
    if not processes:
        result['errors'].append(dict(path=str(proc), error='No visible process directories'))
    for process in processes:
        if int(process.name) == os.getpid():
            continue
        try:
            descriptors = list((process / 'fd').iterdir())
            result['inspected_pids'].append(int(process.name))
        except FileNotFoundError:
            result['exited_pids'].append(int(process.name))
            continue
        except OSError as exc:
            result['errors'].append(dict(path=str(process / 'fd'), error=str(exc)))
            continue
        for descriptor in descriptors:
            try:
                target = os.readlink(descriptor)
                if not target.startswith('/dev/'):
                    continue
                item = dict(pid=int(process.name), fd=descriptor.name, target=target)
                gpu_named = bool(re.match(r'^/dev/(?:kfd|dri/|dcu|hcu|hycu|nvidia)', target))
                ordinary = bool(re.match(
                    r'^/dev/(?:pts/(?:\d+|ptmx)|tty\w*|null|zero|random|urandom|full|console|ptmx)$', target))
                is_char = stat.S_ISCHR(descriptor.stat().st_mode)
                item.update(character_device=is_char, gpu_named=gpu_named)
                result['devices'].append(item)
                if gpu_named or (is_char and not ordinary):
                    result['blockers'].append(item)
            except FileNotFoundError:
                # Processes may exit or close/reuse handles during the snapshot.
                continue
            except OSError as exc:
                result['errors'].append(dict(path=str(descriptor), error=str(exc)))
    return result


def preflight(repo, out):
    probes = [command(['git', 'status', '--porcelain=v1', '--untracked-files=all'], repo),
              command(['git', 'rev-parse', 'HEAD'], repo),
              command(['git', 'branch', '--show-current'], repo),
              command(['ps', '-eo', 'pid=,ppid=,args='], repo),
              command(['rocm-smi'], repo)]
    write(out, 'preflight.json', probes)
    if any(p.get('returncode') != 0 for p in probes):
        raise RuntimeError('INCOMPLETE: a read-only preflight command failed')
    # No branch creation/switch is performed, including on a dirty server.
    processes = {}
    for line in probes[3]['stdout'].splitlines():
        fields = line.strip().split(None, 2)
        if len(fields) == 3:
            processes[int(fields[0])] = (int(fields[1]), fields[2])
    ancestors = {os.getpid()}
    pid = os.getpid()
    while pid in processes and processes[pid][0] not in ancestors:
        pid = processes[pid][0]
        ancestors.add(pid)
    busy = [dict(pid=pid, args=args) for pid, (_, args) in processes.items()
            if pid not in ancestors and re.search(
                r'python|benchmark|profiler|profile_inference|abba|rocprof|hipcc', args, re.I)]
    if busy:
        write(out, 'busy.json', busy)
        raise RuntimeError('INCOMPLETE: other compute-capable processes found; no GPU work started')
    text = probes[4]['stdout']
    header = next((line.split() for line in text.splitlines() if 'HCU%' in line), None)
    rows = [line.split() for line in text.splitlines() if re.match(r'^\s*\d+\s', line)]
    if not header or not rows:
        raise RuntimeError('INCOMPLETE: unable to parse vendor device utilization')
    index = header.index('HCU%')
    if any(len(row) <= index or float(row[index].rstrip('%')) != 0 for row in rows):
        raise RuntimeError('INCOMPLETE: device utilization is nonzero')
    ownership = scan_device_handles()
    ownership['node_inventory'] = {str(p): p.exists() for p in
                                   [Path('/dev/kfd'), Path('/dev/dri'), Path('/dev/hcu'), Path('/dev/dcu')]}
    write(out, 'device_ownership.json', ownership)
    if ownership['errors'] or ownership['blockers']:
        raise RuntimeError('INCOMPLETE: GPU/unknown character-device handles or unreadable process handles found')
    hashes = {}
    for name, expected in EXPECTED.items():
        payload = (repo / name).read_bytes()
        hashes[name] = hashlib.sha256(payload).hexdigest()
        if hashes[name] != expected:
            write(out, 'source_hashes.json', hashes)
            raise RuntimeError('INCOMPLETE: reviewed repository source changed: ' + name)
    write(out, 'source_hashes.json', hashes)


def observe(repo, out):
    import torch
    sys.path[:0] = [str(repo), str(repo / 'progen2')]
    from models.progen.configuration_progen import ProGenConfig
    from models.progen.modeling_progen import ProGenAttention
    from qkv_fp32_optimized.core import install_grouped_full_head
    from attention_core.core import install_sdpa
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from tokenizers import Tokenizer

    if torch.version.hip is None or not torch.cuda.is_available():
        raise RuntimeError('INCOMPLETE: HIP device not available')
    config = ProGenConfig.from_json_file(str(repo / 'progen2/checkpoints/progen2-medium/config.json'))
    props = torch.cuda.get_device_properties(0)
    if 'gfx936' not in getattr(props, 'gcnArchName', ''):
        raise RuntimeError('INCOMPLETE: target architecture is not confirmed gfx936')
    if torch.get_default_dtype() != torch.float32:
        raise RuntimeError('INCOMPLETE: unexpected default dtype')
    torch.manual_seed(20261031)
    attn = ProGenAttention(config).eval().to(device='cuda:0', dtype=torch.float32)
    assert (attn.num_attention_heads, attn.head_dim) == (16, 96)
    with torch.inference_mode():
        install_grouped_full_head(attn, ProGenAttention, config.max_position_embeddings)
        install_sdpa(attn, ProGenAttention, 'native')
    original = attn._attn
    scale = original.__func__.__kwdefaults__['_scale']
    tokenizer = Tokenizer.from_file(str(repo / 'progen2/tokenizer.json'))
    cases = json.loads((repo / 'public_test_data/public_cases.json').read_text())
    loads = []
    for case in cases['loads']:
        row = {key: case.get(key) for key in ('id', 'batch_size', 'prefix_tokens', 'new_tokens')}
        row['actual_prefix_lengths'] = [len(tokenizer.encode(x).ids) for x in case['prefixes']]
        loads.append(row)
    write(out, 'runtime.json', dict(
        torch=torch.__version__, hip=torch.version.hip, device=str(props),
        architecture=props.gcnArchName, default_dtype=str(torch.get_default_dtype()),
        scale=scale, scale_hex=scale.hex(), scale_type=type(scale).__name__,
        scale_attn=float(attn.scale_attn), heads=attn.num_attention_heads,
        head_dim=attn.head_dim, dropout=attn.attn_dropout.p, loads=loads,
        scope='One random-weight Attention instance using reviewed integration installers. '
              'Not full-model execution, operator acceptance, or performance evidence.'))

    def describe(t):
        return dict(shape=list(t.shape), dtype=str(t.dtype), stride=list(t.stride()),
                    contiguous=t.is_contiguous(), storage_offset=t.storage_offset())

    def capture(self, query, key, value, attention_mask=None, head_mask=None):
        record = dict(q=describe(query), k=describe(key), v=describe(value),
                      q_len=query.size(-2), kv_len=key.size(-2),
                      attention_mask=attention_mask is not None, head_mask=head_mask is not None,
                      is_causal=query.size(-2) == key.size(-2) and query.size(-2) > 1,
                      all_kv_visible=query.size(-2) == 1)
        output, weights = original(query, key, value, attention_mask, head_mask)
        record.update(output=describe(output), output_finite=bool(torch.isfinite(output).all()),
                      attention_weights_returned=weights is not None)
        with (out / 'layouts.jsonl').open('a') as stream:
            stream.write(json.dumps(record) + '\n')
        if not record['output_finite']:
            raise RuntimeError('INCOMPLETE: existing Math SDPA output is nonfinite; stop before new kernel')
        return output, weights

    attn._attn = MethodType(capture, attn)
    # Existing forward arithmetic is called unchanged. No alternative Attention
    # implementation or new Triton kernel is introduced in this stage.
    with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
        for batch in (1, 4, 8):
            for length in (32, 512):
                hidden = torch.randn(batch, length, config.hidden_size, device='cuda:0')
                _, past = attn(hidden, use_cache=True)
                hidden = torch.randn(batch, 1, config.hidden_size, device='cuda:0')
                attn(hidden, layer_past=past, use_cache=True)
                del past
            # Synthetic contiguous caches isolate the actual decode cat/stride
            # behavior at operator-test target lengths, without full generation.
            for length in ((32, 64, 128, 256, 512, 544, 575) if batch == 4
                           else (32, 64, 128, 256, 512, 544)):
                past = tuple(torch.zeros(batch, 16, length - 1, 96, device='cuda:0') for _ in range(2))
                hidden = torch.randn(batch, 1, config.hidden_size, device='cuda:0')
                attn(hidden, layer_past=past, use_cache=True)
                del past
    torch.cuda.synchronize()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo', type=Path, default=Path('/root/progen2-contest'))
    args = parser.parse_args()
    repo = args.repo.resolve(strict=True)
    home = Path('/public/home/xdzs2026_b0651').resolve(strict=True)
    root = (repo / 'data/fp32-flash-attention').resolve()
    if not repo.is_relative_to(home) or not root.is_relative_to(home):
        parser.error('Repository/output must stay in persistent home')
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out = Path(tempfile.mkdtemp(prefix=stamp + '-layout-', dir=root))
    # Set every compilation/temp path before importing any framework. Do not
    # alter or reuse the cache of an ongoing integration experiment.
    for name, child in [('TMPDIR', 'tmp'), ('TRITON_CACHE_DIR', 'triton'),
                        ('TORCH_EXTENSIONS_DIR', 'extensions'), ('XDG_CACHE_HOME', 'cache'),
                        ('CUDA_CACHE_PATH', 'cuda-cache'), ('MIOPEN_CUSTOM_CACHE_DIR', 'miopen'),
                        ('MIOPEN_USER_DB_PATH', 'miopen-db'), ('PYTHONPYCACHEPREFIX', 'pycache')]:
        path = out / child
        path.mkdir()
        os.environ[name] = str(path)
    tempfile.tempdir = os.environ['TMPDIR']
    os.environ['PYTORCH_TUNABLEOP_ENABLED'] = '0'
    os.environ['PYTORCH_TUNABLEOP_TUNING'] = '0'
    status = dict(status='INCOMPLETE', stage='layout', step='preflight', completed=False)
    shutil.copyfile(__file__, out / 'probe_layout.py')
    with (out / 'run.log').open('w') as log, contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
        try:
            preflight(repo, out)
            status['step'] = 'observe'
            observe(repo, out)
            status.update(completed=True, note='Layout probe complete; no prototype tested')
        except Exception as exc:
            status['reason'] = str(exc)
            traceback.print_exc()
    write(out, 'status.json', status)
    archive = out.with_suffix('.tar.gz')
    with archive.open('xb') as stream:
        with tarfile.open(fileobj=stream, mode='w:gz') as tar:
            # Compiled caches can be large; keep them persistent locally and
            # return logs/metadata/source only. No cache is deleted.
            for name in ['probe_layout.py', 'preflight.json', 'device_ownership.json',
                         'source_hashes.json', 'busy.json', 'runtime.json',
                         'layouts.jsonl', 'run.log', 'status.json']:
                if (out / name).is_file():
                    tar.add(out / name, arcname=out.name + '/' + name)
    print('STATUS=' + json.dumps(status))
    print('ARCHIVE=' + str(archive))
    print('ARCHIVE_SHA256=' + hashlib.sha256(archive.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
FP32_LAYOUT_PROBE_PY
/opt/conda/bin/python -B "$probe_dir/probe_layout.py" --repo "$repo_path"
