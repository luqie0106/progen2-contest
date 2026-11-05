"""Single-process worker, Load1 only: accepted joined_b4_rope integration (A) versus fused verifier RoPE + KV (B)."""
import argparse
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'tools')]
from mlp_native_common import write


def run(out, arm, mode, warmup=1, repeat=3):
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
    from hip_gemv_load3.solution import HipFCOut
    from joined_b4_rope.solution import Solution as Control
    from load1_rope.solution import Solution as Candidate
    from w16a32.solution import HalfFCOut
    from tools.multi_token_full import check_metrics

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
    cases = [c for c in json.loads((ROOT / 'public_test_data/public_cases.json').read_text())['loads']
             if c['id'] == 'load1_b1_l32_g256']
    records = []
    all_kernels = {}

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
                   w16_active=bool(getattr(model, '_fc_out_enabled', False)),
                   out_active=bool(getattr(model, '_out_captured', False) and getattr(model, '_fc_out_enabled', False)),
                   qrope_active=batch == 8 and getattr(model, '_last_route', None) == 'single-graph',
                   merged_active=bool(getattr(model, '_merged_captured', False)),
                   joined_one_active=bool(getattr(model, '_joined_one_captured', False)),
                   b4_rope_active=bool(getattr(model, '_b4_rope_captured', False)),
                   rope_fused_active=bool(getattr(model, '_rope_fused_captured', False)),
                   route=getattr(model, '_last_route', None))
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
            if not all(isinstance(fn, HalfFCOut) for fn in model._fixed_fc_out):
                raise ValueError('Expected W16A32 fc_out callable')
            if model._joined_projection != model._half_projection:
                raise ValueError('Expected W16A32 Joined projection')
            if any(parts['fc_out'] is not fn for parts, fn in zip(model._joined_parts, model._fixed_fc_out)):
                raise ValueError('Unexpected actual fc_out binding')
            compiled = model._fixed_fc_out[0].compiled
            kernels = ({} if compiled is None else
                       {name: metadata(k, out, batch, name) for name, k in zip(('partial', 'finish'), compiled)})
            if not all(b.attn.out_proj.__class__.__name__ == 'Linear' for b in model.blocks):
                raise ValueError('out_proj replacement leaked outside Graph capture')
            if not model._out_captured:
                raise ValueError('Expected W16A32 out_proj Graph route')
            if not all(isinstance(fn, HipFCOut) for fn in model._fixed_fc_out):
                raise ValueError('Expected HIP fc_out callable')
            if not all(fn.__class__.__name__ == 'TiledFCOut' for fn in model._fixed_fc_out):
                raise ValueError('Unexpected tiled fc_out binding')
            if not row['merged_active'] or not row['joined_one_active'] or row['b4_rope_active'] != (arm == 'B' and batch == 4):
                raise ValueError('Merged out_proj or one-launch Joined route differs from arm')
            if not all(fn.__class__.__name__ == 'MergedOutProj' for fn in model._half_out):
                raise ValueError('Unexpected tiled out_proj binding')
            row['hip_gemv'] = dict(path=model.hip_library['path'], sha256=model.hip_library['sha256'])
            all_kernels[str(batch)] = kernels
            write(out / 'fc-out-kernels.json', all_kernels)
        if any(b.attn.out_proj.__class__.__name__ != 'Linear' or b.mlp.fc_out.__class__.__name__ != 'Linear' for b in model.blocks):
            raise ValueError('Load1 W16 module replacement leaked outside Graph capture')
        if not target and getattr(model, '_fc_out_enabled', False):
            raise ValueError('W16A32 active for an unrelated request')
        if not target and not warmup:
            row['diagnostics'] = model.route_diagnostics()
            write(out / 'records.json', records)
            expected_route = 'verify-graph' if case['id'] == 'load1_b1_l32_g256' else 'multi-k16'
            if row['diagnostics']['route'] != expected_route:
                raise ValueError('Unexpected Load1/4 route')
            check_metrics(row['diagnostics']['metrics'], batch, length, count, 16)
            if row['rope_fused_active'] != (arm == 'B'):
                raise ValueError('Fused verifier RoPE route differs from arm')
            if expected_route == 'verify-graph' and row['diagnostics']['verify_replays'] != len(row['diagnostics']['metrics']['iterations']):
                raise ValueError('Verifier Graph replay count differs from iterations')

    if mode == 'tokens':
        for case in cases:
            generate(case)
    else:
        for case in cases:
            for _ in range(warmup):
                generate(case, warmup=True)
            for _ in range(repeat):
                generate(case, timed=True)
    write(out / 'complete.json', {'arm': arm, 'mode': mode})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--arm', choices=('A', 'B'), required=True)
    parser.add_argument('--mode', choices=('tokens', 'bench'), required=True)
    parser.add_argument('--warmup', type=int, default=1)
    parser.add_argument('--repeat', type=int, default=3)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.out, args.arm, args.mode, args.warmup, args.repeat)
