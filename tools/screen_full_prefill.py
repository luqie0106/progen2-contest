"""Diagnostic ABBA screen; no changes to the official benchmark."""
import json, statistics, sys, traceback
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import public_test as contest
contest.configure_runtime()
import torch
from torch._dynamo.utils import counters
from full_prefill_compile.timed import TimedSolution
from full_prefill_compile.validation import layout, numerical_difference

out = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else ROOT / 'results/full-prefill-screen'
out.mkdir(parents=True, exist_ok=False)
report = {'status': 'RUNNING', 'scope': 'LN + complete MLP gelu_new; residual add separately; attention eager', 'numerical_acceptance': 'exact complete tokens; logits and KV values diagnostic; KV layout required', 'loads': []}
def save():
    (out/'result.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
def stats():
    return dict(counters['stats'])
def snapshot_profile(s, load):
    # Separate, unmeasured diagnostic. CUDA is the PyTorch name for HIP activity.
    from torch.profiler import profile, ProfilerActivity
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        s.generate(load['prefixes'], load['new_tokens'])
        torch.cuda.synchronize()
    trace = out / ('candidate-trace.json' if s.prefill_experiment['enabled'] else 'baseline-trace.json')
    prof.export_chrome_trace(str(trace))
    events = json.loads(trace.read_text(encoding='utf-8')).get('traceEvents', [])
    return sum(1 for event in events if event.get('cat', '').lower() == 'kernel')
try:
    save()
    if not torch.cuda.is_available() or torch.version.hip is None:
        raise RuntimeError('Requires real DCU PyTorch HIP')
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    report['environment'] = {'torch': torch.__version__, 'hip': torch.version.hip,
        'device': torch.cuda.get_device_name(0), 'matmul_precision': torch.get_float32_matmul_precision(),
        'matmul_tf32': torch.backends.cuda.matmul.allow_tf32, 'cudnn_tf32': torch.backends.cudnn.allow_tf32}
    loads = json.loads((ROOT/'public_test_data/public_cases.json').read_text(encoding='utf-8'))['loads']
    s = TimedSolution(str(ROOT/'progen2/checkpoints/progen2-medium'), str(ROOT/'progen2/tokenizer.json'), 'cuda:0')
    def check_prefill(load, row):
        encoded = [s.tokenizer.encode(p).ids for p in load['prefixes']]
        with torch.inference_mode(), torch.cuda.device(s.device), s._math():
            ids = torch.tensor(encoded, dtype=torch.long, device=s.device)
            s.prefill_experiment['enabled'] = False
            baseline = s.model(input_ids=ids, use_cache=True, output_attentions=False,
                               output_hidden_states=False, return_dict=True)
            ref_logits = baseline.logits.cpu()
            ref_cache = [(layout(k), layout(v), k.cpu(), v.cpu()) for k, v in baseline.past_key_values]
            del baseline
            s.prefill_experiment['enabled'] = True
            s.prefill_experiment['diagnostics'] = []
            s.prefill_experiment['diagnostics_enabled'] = True
            try:
                result = s.model(input_ids=ids, use_cache=True, output_attentions=False,
                                 output_hidden_states=False, return_dict=True)
            finally:
                s.prefill_experiment['diagnostics_enabled'] = False
                row['block_diagnostics'] = s.prefill_experiment['diagnostics']
                save()
            validation = {'logits': numerical_difference(result.logits.cpu(), ref_logits),
                          'kv_layout_equal': True, 'kv': []}
            if len(result.past_key_values) != len(ref_cache):
                raise RuntimeError('Prefill cache layer count changed')
            for index, ((k, v), (k_layout, v_layout, rk, rv)) in enumerate(zip(result.past_key_values, ref_cache)):
                if layout(k) != k_layout or layout(v) != v_layout:
                    raise RuntimeError('Prefill cache layout changed at layer %d' % index)
                validation['kv'].append({'layer': index,
                    'key': numerical_difference(k.cpu(), rk),
                    'value': numerical_difference(v.cpu(), rv)})
        return validation

    def screen(load):
        row = {'id': load['id'], 'runs': []}
        report['loads'].append(row); save()
        for enabled in (False, True):
            s.prefill_experiment['enabled'] = enabled
            s.timing = False
            s.generate(load['warmup_prefixes'], load['new_tokens'])
            # Also specialize the actual inputs before the measured interval.
            output = s.generate(load['prefixes'], load['new_tokens'])
            if output != load['reference_outputs']:
                raise RuntimeError('NUMERICAL_FAILURE: complete warmup tokens differ from reference')
        if load is loads[3]:
            row['prefill_validation'] = check_prefill(load, row)
        s.capture_before = s._capture_count
        s.timing = True
        before = stats()
        for enabled in (False, True, True, False):
            s.prefill_experiment['enabled'] = enabled
            for _ in range(3):
                output = s.generate(load['prefixes'], load['new_tokens'])
                if output != load['reference_outputs']:
                    raise RuntimeError('NUMERICAL_FAILURE: complete measured tokens differ from reference')
                row['runs'].append({'candidate': enabled, 'timing': s.last_timing, 'tokens': output})
                save()
        row['stats_before'] = before; row['stats_after'] = stats()
        if row['stats_before'] != row['stats_after']:
            raise RuntimeError('Compilation counters changed during measured runs')
        for enabled, name in ((False, 'baseline'), (True, 'candidate')):
            samples = [r['timing'] for r in row['runs'] if r['candidate'] == enabled]
            row[name] = {k: statistics.mean(x[k] for x in samples) for k in samples[0]}
        row['full_token_equal'] = True
        row['generation_gain'] = 1 - row['candidate']['host_ms']/row['baseline']['host_ms']
        save()
        return row
    row = screen(loads[3])
    # Profile separately, after timing; zero indicates unsupported/unavailable and must not be interpreted as a kernel count.
    s.timing = False
    row['kernel_counts'] = {}
    for enabled, name in ((False, 'baseline'), (True, 'candidate')):
        s.prefill_experiment['enabled'] = enabled
        try:
            count = snapshot_profile(s, loads[3])
            row['kernel_counts'][name] = count if count else None
        except Exception as exc:
            row['kernel_counts'][name] = None
            row['kernel_counts'][name+'_error'] = repr(exc)
    save()
    if any(row['kernel_counts'].get(k) is None for k in ('baseline', 'candidate')):
        raise RuntimeError('Kernel profiler unavailable; inspect trace and rerun only the diagnostic')
    if row['generation_gain'] < 0.03:
        report['status'] = 'NO_GAIN'
    else:
        for load in loads[:3]: screen(load)
        rows = report['loads']
        report['status'] = ('POSITIVE_CANDIDATE' if all(r['generation_gain'] > -0.01 for r in rows)
            and sum(r['candidate']['host_ms'] for r in rows) < sum(r['baseline']['host_ms'] for r in rows) else 'NO_GAIN')
except BaseException as exc:
    report['status'] = 'INCOMPLETE'
    report['error'] = repr(exc)
    report['traceback'] = traceback.format_exc()
    raise
finally:
    save()
    print('RESULT_DIR:', out, flush=True)
    print('STATUS:', report['status'], flush=True)
