"""Diagnostic single-Graph control matched to an existing Jacobi probe."""
import hashlib
import json
import time
from pathlib import Path

from tools.multi_token_real import check_jacobi


class ProgressGraph:
    def __init__(self, graph, threshold, torch, device):
        self.graph, self.threshold, self.torch, self.device = graph, threshold, torch, device
        self.calls = 0
        self.started = None
        self.boundary = {}

    def replay(self):
        self.graph.replay()
        self.calls += 1
        if self.calls == self.threshold - 1:
            self.torch.cuda.synchronize(self.device)
            self.boundary['wall_s'] = time.perf_counter() - self.started
            self.boundary['replays'] = self.calls


def check_matched(result):
    assert result['status'] == 'completed' and result['decision'] == 'INCONCLUSIVE'
    assert result['precision']['parameters_fp32'] and not result['precision']['tf32']
    assert len(result['matched_controls']) == 2
    for row in result['matched_controls']:
        assert row['exact'] and row['prefix_exact']
        assert row['threshold'] == min(row['prior_generated'])
        assert row['replays_at_boundary'] == row['threshold'] - 1
        assert row['captures_before'] == row['captures_after']
        assert row['route']['route'] == 'single-graph'
        assert row['fc_out_bound'] and row['prefix_wall_s'] > 0
    return dict(offline_check='PASS', decision='INCONCLUSIVE',
                limitation='Instrumented cross-run prefix diagnostic; not complete candidate performance or ABBA')


def matched_screen(root, prior_path, result, save, torch, device, cases):
    from submission.solution import Solution
    prior_file = prior_path / 'result.json'
    prior_bytes = prior_file.read_bytes()
    prior = json.loads(prior_bytes)
    if prior.get('stage') != 'jacobi-probe':
        raise ValueError('Explicit prior result is not a jacobi-probe')
    check_jacobi(prior)
    for name, digest in prior['identity']['computation_sha256'].items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError('Prior computation source differs: ' + name)
    if (prior['identity']['arch'] != result['identity']['arch'] or
            prior['identity']['torch'] != result['identity']['torch'] or
            prior['identity']['hip'] != result['identity']['hip']):
        raise ValueError('Prior device/software identity differs')
    result.update(matched_controls=[], prior_result_sha256=hashlib.sha256(prior_bytes).hexdigest(),
                  prior_commit=prior['identity']['commit'],
                  scope='Instrumented full-request control to the slowest prior candidate progress',
                  limitations=['Different runs; timing is diagnostic, not ABBA or a complete candidate result.',
                               'Control boundary synchronizes and excludes final output conversion.',
                               'Prior public-case input hashes were not recorded; saved outputs and references are checked.',
                               'All control rows reach the slowest candidate position; other candidate rows advanced further.'])
    save()
    control = Solution(str(root / 'progen2/checkpoints/progen2-medium'),
                       str(root / 'progen2/tokenizer.json'), str(device))
    result['precision'] = dict(parameters_fp32=all(p.dtype == torch.float32 for p in control.model.parameters()),
                               tf32=torch.backends.cuda.matmul.allow_tf32,
                               matmul=torch.get_float32_matmul_precision())
    if not result['precision']['parameters_fp32'] or result['precision']['tf32']:
        raise ValueError('Control parameters must be FP32')
    save()
    for old in prior['real_loads']:
        load = next(x for x in cases if x['id'] == old['id'])
        if load['reference_outputs'] != old['reference_outputs']:
            raise ValueError('Prior references differ from current public cases')
        count = load['new_tokens']
        threshold = min(old['final']['generated'])
        if not 1 < threshold < count:
            raise ValueError('Prior candidate progress is outside the diagnostic range')
        control.reset()
        control.generate(load['warmup_prefixes'], count)
        control.reset()
        torch.cuda.synchronize(device)
        if 'loaded_libraries' not in result['identity']:
            from tools.run_multi_token_verification import file_sha
            maps = Path('/proc/self/maps').read_text()
            libraries = sorted({line.split()[-1] for line in maps.splitlines()
                                if '/' in line and any(key in line for key in ('rocblas', 'hipblas', 'progen_mlp_native'))})
            result['identity']['loaded_libraries'] = [dict(path=name, sha256=file_sha(name)) for name in libraries]
            result['prior_loaded_libraries'] = prior['identity']['loaded_libraries']
            save()
        original = control._graph
        if original is None:
            raise ValueError('Warmup did not prepare a control Graph')
        before = control._capture_count
        proxy = ProgressGraph(original, threshold, torch, device)
        control._graph = proxy
        try:
            proxy.started = time.perf_counter()
            outputs = control.generate(load['prefixes'], count)
            torch.cuda.synchronize(device)
        finally:
            control._graph = original
        fc_out_bound = (getattr(control, '_fc_out_enabled', False)
                        and len(control._joined_parts) == len(control._fixed_fc_out) > 0
                        and all(parts['fc_out'] is fn for parts, fn in
                                zip(control._joined_parts, control._fixed_fc_out)))
        row = dict(id=load['id'], threshold=threshold, prior_generated=old['final']['generated'],
                   prior_candidate_wall_s=old['time_s'], prefix_wall_s=proxy.boundary['wall_s'],
                   replays_at_boundary=proxy.boundary['replays'], captures_before=before,
                   captures_after=control._capture_count, route=control.route_diagnostics(),
                   fc_out_bound=fc_out_bound, exact=outputs == load['reference_outputs'],
                   prefix_exact=all(full.startswith(prefix) for full, prefix in zip(outputs, old['outputs'])))
        result['matched_controls'].append(row)
        save()
        print('MATCHED_CONTROL', row['id'], 'generated=', threshold, 'prefix_wall_s=', row['prefix_wall_s'],
              'prior_candidate_wall_s=', row['prior_candidate_wall_s'], 'exact=', row['exact'], flush=True)
        if not row['exact'] or not row['prefix_exact'] or not row['fc_out_bound']:
            raise ValueError('Matched control correctness or route gate failed')
        if before != control._capture_count:
            raise ValueError('Control captured a graph in the timed request')
