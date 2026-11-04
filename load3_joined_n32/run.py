"""Isolated Joined N64/N32 numerical and graph timing screen on real Load3 activations."""
import argparse
import hashlib
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tarfile
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
from linear_budget.probe import event_samples, write
from linear_budget.run import git, read, telemetry
from run_storage import create_run_dir, set_run_permissions
from fc_out_integration.run import committed_hashes

BASE = '48b1f1370f2b07eb41905b87ce6fcc08fa5e6b01'
LOAD = 'load3_b4_l32_g512'
POSITIONS = (32, 287, 542)
ORDER = ('A1', 'B1', 'B2', 'A2')
SOURCES = ('load3_joined_n32/run.py', 'load3_joined_n32/kernel.py', 'persistent_decode/kernel.py',
           'load23_joined/solution.py', 'submission/solution.py', 'fc_out_integration/solution.py')
POLICY = dict(base=BASE, load=LOAD, positions=list(POSITIONS), order=list(ORDER),
              layers=27, samples_per_stage=20, numeric='finite and bitwise exact QKV and fc_in',
              gate='each position: median reduction >=2%, both paired medians faster',
              candidate_full_generation='NOT_RUN')


def summarize(raw):
    if [row['position'] for row in raw['sweeps']] != list(POSITIONS):
        raise ValueError('Missing position sweeps')
    rows = []
    for row in raw['sweeps']:
        stages = row['samples_ms']
        if set(stages) != set(ORDER) or any(len(xs) != 20 or any(not math.isfinite(x) or x <= 0 for x in xs)
                                            for xs in stages.values()):
            raise ValueError('Invalid raw timing samples')
        a = statistics.median(stages['A1'] + stages['A2'])
        b = statistics.median(stages['B1'] + stages['B2'])
        mirrors = [100 * (1 - statistics.median(stages['B'+i]) / statistics.median(stages['A'+i]))
                   for i in ('1', '2')]
        reduction = 100 * (1 - b/a)
        rows.append(dict(position=row['position'], n64_ms=a, n32_ms=b, reduction_pct=reduction,
                         mirrors_pct=mirrors, passed=reduction >= 2 and min(mirrors) > 0))
    return dict(decision='LOCAL_OPERATOR_PASS' if all(r['passed'] for r in rows) else 'NO_GAIN',
                sweeps=rows, candidate_full_generation='NOT_RUN')


def collect(model, case):
    from load23_joined.solution import Solution as Joined

    saved = {}
    allocate = model._allocate
    selected = model._joined_projection
    position = None

    def observed_allocate(batch, capacity):
        nonlocal selected
        allocate(batch, capacity)
        selected = model._joined_projection
        assert (batch, capacity) == (4, 544) and selected.__func__ is Joined._joined_projection

        def observed_projection(layer, x):
            nonlocal position
            if layer == 0:
                position = int(model._position.item())
            if position in POSITIONS:
                copied = x.clone()
                assert copied.stride() == x.stride()
                saved[position, layer] = copied
            return selected(layer, x)

        model._joined_projection = observed_projection

    mode = model.decode_mode
    model._allocate = observed_allocate
    try:
        model.reset()
        model.decode_mode = 'eager'
        tokens = model.generate(case['prefixes'], case['new_tokens'])
    finally:
        model.decode_mode = mode
        model._allocate = allocate
        model._joined_projection = selected
    assert tokens == case['reference_outputs'] and model._fc_out_enabled
    assert set(saved) == {(pos, layer) for pos in POSITIONS for layer in range(27)}
    return saved, tokens


def compare(torch, left, right):
    return len(left) == len(right) and all(
        len(a) == len(b) == 2 and all(
            x.shape == y.shape == (4, 1, width) and x.dtype == y.dtype == torch.float32
            and torch.equal(x, y) and bool(torch.isfinite(x).all())
            for x, y, width in zip(a, b, (4608, 6144)))
        for a, b in zip(left, right))


def run(folder):
    head = git('rev-parse', 'HEAD')
    if git('status', '--porcelain', '--untracked-files=no'):
        raise ValueError('Tracked changes')
    subprocess.run(['git', 'merge-base', '--is-ancestor', BASE, head], cwd=ROOT, check=True)
    if any(not p.startswith('load3_joined_n32/') for p in git('diff', '--name-only', BASE, head).splitlines()):
        raise ValueError('Integration sources changed')
    sources = {p: hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in SOURCES}
    assert sources == committed_hashes(head, SOURCES)
    write(folder / 'identity.json', dict(base=BASE, head=head, sources=sources))
    write(folder / 'policy.json', POLICY)
    telemetry(folder, 'before')
    os.environ.update(CAP288_EFFECTIVE_RUN=str(folder), CAP288_EFFECTIVE_BATCHES='1,4,8',
                      PROGEN_QKV_GROUPED='1', PROGEN_QK_JOINT_ROPE='1',
                      PYTORCH_TUNABLEOP_ENABLED='0', PYTORCH_TUNABLEOP_TUNING='0',
                      TRITON_CACHE_DIR=str(folder/'cache/triton'),
                      TORCHINDUCTOR_CACHE_DIR=str(folder/'cache/inductor'))
    from cap288_effective_length.runtime import install_run_cache
    install_run_cache()
    import public_test as contest
    contest.configure_runtime()
    import torch
    from tools.cross_module_gemm_worker import pin_verified_extension
    from mlp_native_environment import environment, require_runtime
    from linear_budget.runtime import identity
    from fc_out_splitk4.probe import graph, metadata
    from persistent_decode.kernel import project as n64
    from load3_joined_n32.kernel import project as n32

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.tunable.enable(False)
    torch.cuda.tunable.tuning_enable(False)
    before = environment(torch)
    require_runtime(torch, before)
    assert str(before['arch']).startswith('gfx936')
    write(folder / 'environment-before.json', before)
    pre = read(ROOT / 'fc_out_full/prerequisite.json')['runtime_identity']
    assert all(before[k] == v for k, v in pre['environment'].items() if k != 'loaded_libraries')
    gate = folder / 'native-prerequisite'
    gate.mkdir()
    write(gate / 'runtime.json', dict(extension_sha256=pre['extension_sha256']))
    assert os.environ.get('PROGEN_MLP_NATIVE_SO'), 'Set PROGEN_MLP_NATIVE_SO to accepted native extension'
    pin_verified_extension(gate, folder)
    model = contest.load_solution(ROOT / 'submission', ROOT / 'progen2/checkpoints/progen2-medium',
                                  ROOT / 'progen2/tokenizer.json', 'cuda:0')
    case = next(c for c in read(ROOT / 'public_test_data/public_cases.json')['loads'] if c['id'] == LOAD)
    raw = dict(sweeps=[], numerical=[])
    with torch.cuda.device(model.device), torch.inference_mode(), model._math():
        xs, tokens = collect(model, case)
        write(folder / 'reference-outputs.json', tokens)
        runtime = identity(model, torch)
        write(folder / 'runtime.json', runtime)
        assert {k: runtime[k] for k in pre} == pre
        weights, biases = model._joined_weights, model._joined_biases

        def control(layer, x):
            return n64(x, weights[layer], biases[layer], persistent=False, workers=168)

        def candidate(layer, x):
            return n32(x, weights[layer], biases[layer])

        for pos in POSITIONS:
            values = {'n64': [], 'n32': []}
            layouts = []
            for layer in range(27):
                x = xs[pos, layer]
                assert x.shape == (4, 1, 1536) and bool(torch.isfinite(x).all())
                a, ka = control(layer, x)
                b, kb = candidate(layer, x)
                values['n64'].append(tuple(y.cpu() for y in a))
                values['n32'].append(tuple(y.cpu() for y in b))
                layouts.append(list(x.stride()))
                if (pos, layer) == (POSITIONS[0], 0):
                    write(folder / 'kernels.json', dict(n64=metadata(ka, folder, 4, 'joined-n64'),
                                                        n32=metadata(kb, folder, 4, 'joined-n32')))
            path = folder / f'values-{pos}.pt'
            torch.save(values, path)
            exact = compare(torch, values['n64'], values['n32'])
            raw['numerical'].append(dict(position=pos, file=path.name, exact=exact,
                                         input_strides=layouts,
                                         sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            write(folder / 'raw.json', raw)
            if not exact:
                failed = [layer for layer in range(27) if not
                          compare(torch, values['n64'][layer:layer+1], values['n32'][layer:layer+1])]
                raise ValueError(f'NUMERICAL_FAILURE: position {pos}, layers {failed}')

        for pos in POSITIONS:
            inputs = [xs[pos, layer] for layer in range(27)]
            funcs = [[lambda x, layer=layer, fn=fn: fn(layer, x)[0] for layer in range(27)]
                     for fn in (control, candidate)]
            a, ao = graph(torch, funcs[0], inputs)
            b, bo = graph(torch, funcs[1], inputs)
            for _ in range(3):
                a.replay()
                b.replay()
            torch.cuda.synchronize()
            expected = torch.load(folder / f'values-{pos}.pt', map_location='cpu', weights_only=True)

            def check_graph_outputs():
                for outputs, name in ((ao, 'n64'), (bo, 'n32')):
                    actual = [tuple(y.cpu() for y in pair) for pair in outputs]
                    if not compare(torch, actual, expected[name]):
                        raise ValueError(f'NUMERICAL_FAILURE: {name} Graph at position {pos}')

            check_graph_outputs()
            timings = {stage: event_samples(torch, a if stage[0] == 'A' else b) for stage in ORDER}
            check_graph_outputs()
            raw['sweeps'].append(dict(position=pos, samples_ms=timings))
            write(folder / 'raw.json', raw)
            print('SWEEP_COMPLETE', pos, flush=True)
            del a, b, ao, bo
    write(folder / 'report.json', summarize(raw))
    telemetry(folder, 'after')


def review(folder):
    import torch
    raw = read(folder / 'raw.json')
    assert read(folder / 'policy.json') == POLICY
    identity = read(folder / 'identity.json')
    assert identity['base'] == BASE
    assert identity['sources'] == committed_hashes(identity['head'], SOURCES)
    case = next(c for c in read(ROOT / 'public_test_data/public_cases.json')['loads'] if c['id'] == LOAD)
    assert read(folder / 'reference-outputs.json') == case['reference_outputs']
    pre = read(ROOT / 'fc_out_full/prerequisite.json')['runtime_identity']
    runtime = read(folder / 'runtime.json')
    assert {k: runtime[k] for k in pre} == pre
    assert [r['position'] for r in raw['numerical']] == list(POSITIONS)
    for row in raw['numerical']:
        path = folder / f"values-{row['position']}.pt"
        assert path.name == row['file'] and hashlib.sha256(path.read_bytes()).hexdigest() == row['sha256']
        values = torch.load(path, map_location='cpu', weights_only=True)
        assert len(values['n64']) == len(values['n32']) == 27
        assert row['exact'] and compare(torch, values['n64'], values['n32'])
    kernels = read(folder / 'kernels.json')
    assert set(kernels) == {'n64', 'n32'}
    for kernel in kernels.values():
        item = kernel['hsaco']
        assert Path(item['file']).name == item['file']
        assert hashlib.sha256((folder/item['file']).read_bytes()).hexdigest() == item['sha256']
    report = summarize(raw)
    assert report == read(folder / 'report.json')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--review', type=Path)
    mode.add_argument('--worker', type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.review:
        assert (args.review / 'exit-code.txt').read_text().strip() == '0'
        print(review(args.review))
    elif args.worker:
        run(args.worker)
    else:
        folder = create_run_dir(Path('/public/home/xdzs2026_b0651/results'), ROOT)
        print('RESULT_DIRECTORY', folder, flush=True)
        code = 0
        try:
            log = folder / 'worker.log'
            print('WORKER_LOG', log, flush=True)
            with log.open('w') as handle:
                worker = subprocess.run([sys.executable, '-u', str(Path(__file__).resolve()),
                                         '--worker', str(folder)], cwd=ROOT, stdout=handle,
                                        stderr=subprocess.STDOUT, env=dict(os.environ, PYTHONHASHSEED='20261103'))
            write(folder / 'worker-exit.json', dict(exit_code=worker.returncode))
            if worker.returncode:
                print('\n'.join(log.read_text(errors='replace').splitlines()[-18:]), flush=True)
                raise ValueError('DCU worker stopped. See worker.log in evidence package.')
            print('DECISION', review(folder)['decision'], flush=True)
        except BaseException as exc:
            code = 1
            write(folder / 'failure.json', dict(error=str(exc), traceback=traceback.format_exc()))
            traceback.print_exc()
        finally:
            (folder / 'exit-code.txt').write_text(str(code)+'\n')
            set_run_permissions(folder)
            archive = folder.with_name(folder.name+'.tar')
            with tarfile.open(archive, 'w', dereference=False) as tar:
                tar.add(folder, arcname=folder.name, filter=lambda entry: None if
                        entry.name.split('/')[1:2] in (['cache'], ['.cache']) else entry)
            archive.chmod(0o777)
            print('EVIDENCE_TAR', archive, flush=True)
        sys.exit(code)
