"""Single-process, full-token or four-load attention tile64 A/B screen."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
from mlp_native_common import write


def run(out, arm, mode):
    import public_test as contest
    from cap288_effective_length.runtime import install_run_cache
    install_run_cache()
    contest.configure_runtime()
    import torch
    from mlp_native_environment import environment, require_runtime
    from mlp_dispatch_token_worker import seed
    from tools.cross_module_gemm_worker import pin_verified_extension
    from linear_budget.runtime import identity
    from full_step_graph_common import check_progress
    from fc_out_splitk4.probe import metadata
    from compile_recording import CompileRecorder
    from load23_attention_tile64.solution import TileProbe as Control, Tile64 as Candidate

    torch.set_num_threads(1)
    seed(torch)
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.tunable.enable(False)
    torch.cuda.tunable.tuning_enable(False)
    env = environment(torch)
    require_runtime(torch, env)
    if not str(env['arch']).startswith('gfx936'):
        raise ValueError('Expected gfx936')
    expected = json.loads((ROOT / 'fc_out_full/prerequisite.json').read_text())
    native_dir = out / 'native-prerequisite'
    native_dir.mkdir(parents=True)
    write(native_dir / 'runtime.json', {'extension_sha256': expected['runtime_identity']['extension_sha256']})
    if not os.environ.get('PROGEN_MLP_NATIVE_SO'):
        raise ValueError('Missing accepted extension')
    pin_verified_extension(native_dir, out)
    cls = Control if arm == 'A' else Candidate
    model = cls(ROOT / 'progen2/checkpoints/progen2-medium', ROOT / 'progen2/tokenizer.json', 'cuda:0')
    actual = identity(model, torch)
    if any(actual[k] != v for k, v in expected['runtime_identity'].items()):
        raise ValueError('Runtime identity differs from accepted integration')
    write(out / 'runtime.json', actual)
    recorder = CompileRecorder(model)
    cases = json.loads((ROOT / 'public_test_data/public_cases.json').read_text())['loads']
    records = []
    all_kernels = {}
    attention_kernels = {}

    def generate(case, warmup=False, timed=False):
        prefixes = case['warmup_prefixes'] if warmup else case['prefixes']
        count, batch, length = case['new_tokens'], case['batch_size'], case['prefix_tokens']
        model.reset()
        before = model._capture_count
        torch.cuda.synchronize()
        ticket = recorder.begin(case['id'], 'measured' if timed else 'warmup' if warmup else 'tokens', len(records) + 1)
        start = time.perf_counter()
        result = model.generate(prefixes, count)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        compilation = recorder.finish(ticket, elapsed_s=elapsed)
        row = dict(load=case['id'], warmup=warmup, timed=timed,
                   elapsed_s=elapsed, outputs=result, capture_before=before,
                   capture_after=model._capture_count, compile=compilation,
                   tile_probe_active=getattr(model, '_tile_active', False),
                   attention_tile=model.tile if getattr(model, '_tile_active', False) else None,
                   tile64_active=bool(getattr(model, '_tile_active', False) and model.tile == 64))
        records.append(row)
        write(out / 'records.json', records)
        contest.validate_outputs(result, batch, count)
        if not warmup and result != case['reference_outputs']:
            raise ValueError('Full generated Token output differs: ' + case['id'])
        if timed and model._capture_count != before:
            raise ValueError('Graph captured during timed generate')
        if timed and (not compilation['available'] or compilation['new_backend_invocations'] != 0):
            raise ValueError('Missing compile observation or new backend invocation during timing')
        target = case['id'] in ('load2_b8_l32_g256', 'load3_b4_l32_g512')
        if target:
            row['diagnostics'] = model.diagnostics()
            write(out / 'records.json', records)
            check_progress(row['diagnostics'], 'C', batch, length, count)
            if not model._fc_out_enabled:
                raise ValueError('Expected fc_out route')
            if not model._tile_active or model._attention_fn.__func__ is not Control._observed_attention:
                raise ValueError('Attention probe route not bound')
            if model.tile != (64 if arm == 'B' else 128):
                raise ValueError('Wrong attention tile')
            attention_kernel = metadata(model._tile_compiled, out, batch, f'attn-tile{model.tile}')
            if 'hsaco' not in attention_kernel:
                raise ValueError('Missing actual attention binary')
            attention_kernels[str(batch)] = attention_kernel
            write(out / 'attention-kernels.json', attention_kernels)
            if any(parts['fc_out'] is not fn for parts, fn in zip(model._joined_parts, model._fixed_fc_out)):
                raise ValueError('Unexpected actual fc_out binding')
            kernels = {name: metadata(k, out, batch, name)
                       for name, k in zip(('partial', 'finish'), model._fixed_fc_out[0].compiled)}
            for role, digest in expected['candidate_kernels'][str(batch)].items():
                if kernels[role].get('hsaco', {}).get('sha256') != digest:
                    raise ValueError('Actual accepted fc_out binary differs')
            all_kernels[str(batch)] = kernels
            write(out / 'fc-out-kernels.json', all_kernels)
        if not target and getattr(model, '_tile_active', False):
            raise ValueError('Attention tile probe active for an unrelated request')

    if mode == 'tokens':
        for case in cases:
            generate(case)
    else:
        for case in cases:
            generate(case, warmup=True)
            for _ in range(3):
                generate(case, timed=True)
    write(out / 'complete.json', {'arm': arm, 'mode': mode})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arm', choices=('A', 'B'), required=True)
    parser.add_argument('--mode', choices=('tokens', 'bench'), required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.out, args.arm, args.mode)
