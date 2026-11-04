"""Bounded full-model prompt-mean embedding Draft and matched controls."""
import time


def prepare_resume(prior_path, output, root, result, cases):
    import hashlib
    import json
    raw = (prior_path / 'result.json').read_bytes()
    prior = json.loads(raw)
    if (prior.get('stage') != 'embedding-probe' or prior.get('status') != 'failed' or
            prior.get('error') != "RuntimeError('rocBLAS status 5')" or prior.get('matched_controls') != []):
        raise ValueError('Expected the explicitly identified failed matched-control run')
    check_candidate_partial(prior)
    if prior['identity']['commit'] != '80489e358d9641b8089fc1f92638b71178c8a1d6':
        raise ValueError('Unexpected candidate execution commit')
    for key in ('integration_base', 'torch', 'hip', 'arch'):
        if prior['identity'][key] != result['identity'][key]:
            raise ValueError('Saved candidate environment differs: ' + key)
    for name, digest in prior['identity']['computation_sha256'].items():
        if name == 'tools/multi_token_embedding.py':
            continue  # Lifecycle and offline checks changed, not candidate computation.
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError('Saved candidate computation source differs: ' + name)
    for load in prior['real_loads']:
        case = next(item for item in cases if item['id'] == load['id'])
        if case['reference_outputs'] != load['reference_outputs']:
            raise ValueError('Current public references differ from saved candidate evidence')
    (output / 'prior_embedding_result.json').write_bytes(raw)
    result.update(real_loads=prior['real_loads'], real_controls=prior['real_controls'],
                  precision=prior['precision'], prior_result_sha256=hashlib.sha256(raw).hexdigest(),
                  prior_identity=prior['identity'], prior_status=prior['status'], prior_error=prior['error'],
                  source_exception=dict(path='tools/multi_token_embedding.py',
                      prior_sha256=prior['identity']['computation_sha256']['tools/multi_token_embedding.py'],
                      current_sha256=hashlib.sha256((root / 'tools/multi_token_embedding.py').read_bytes()).hexdigest(),
                      reason='Control model lifecycle and evidence checking changed; candidate math is unchanged.'),
                  promotion_allowed=False, scope='Control-only diagnostic after failed candidate run',
                  limitations=['Original run remains failed; this does not reinstate its frozen gate.',
                               'Different process and run; instrumented partial timing is not ABBA.',
                               'Current input hashes were not recorded in the saved candidate result.',
                               'Candidate faster rows may have advanced beyond control threshold.'])


def check_resume(output, result):
    import hashlib
    import json
    raw = (output / 'prior_embedding_result.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest() == result['prior_result_sha256']
    prior = json.loads(raw)
    assert result['status'] == 'completed' and result['decision'] == 'INCONCLUSIVE'
    assert result['prior_status'] == prior['status'] == 'failed' and not result['promotion_allowed']
    assert result['prior_error'] == prior['error'] == "RuntimeError('rocBLAS status 5')"
    assert result['real_loads'] == prior['real_loads'] and result['real_controls'] == prior['real_controls']
    assert result['matched_precision']['parameters_fp32'] and not result['matched_precision']['tf32']
    check_candidate_partial(result)
    assert result['candidate_screen_signal'] == check_matched(result)
    return dict(offline_check='PASS', decision='INCONCLUSIVE', promotion_allowed=False,
                cross_run_diagnostic_signal=result['candidate_screen_signal'],
                limitation='Original candidate run remains failed; separate instrumented control is not ABBA')


def check_candidate_partial(result):
    assert result['precision']['parameters_fp32'] and not result['precision']['tf32']
    assert len(result['real_loads']) == len(result['real_controls']) == 2
    controls = {row['id']: row for row in result['real_controls']}
    for load in result['real_loads']:
        assert load['exact'] and load['kv_fp32'] and len(load['iterations']) == 8
        assert len(load['outputs']) == len(load['reference_outputs']) == load['batch']
        assert all(ref.startswith(out) for out, ref in zip(load['outputs'], load['reference_outputs']))
        assert [len(out) for out in load['outputs']] == load['final']['generated']
        generated = [1] * load['batch']
        for iteration in load['iterations']:
            assert len(iteration['rows']) == load['batch']
            for i, row in enumerate(iteration['rows']):
                assert 0 <= row['accepted'] <= row['candidates'] <= 2
                assert row['advanced'] == (row['accepted'] + 1 if row['active'] else 0)
                generated[i] += row['advanced']
                assert row['generated'] == generated[i] <= load['count']
                assert row['logical_kv_length'] == load['length'] + generated[i] - 1
        assert generated == load['final']['generated']
        assert load['final']['logical_kv_lengths'] == [load['length'] + n - 1 for n in generated]
        active = [row for iteration in load['iterations'] for row in iteration['rows'] if row['active']]
        assert load['root_candidates'] == sum(row['candidates'] >= 1 for row in active)
        assert load['root_accepted'] == sum(row['accepted'] >= 1 for row in active)
        assert load['virtual_candidates'] == sum(row['candidates'] >= 2 for row in active)
        assert load['virtual_accepted'] == sum(row['accepted'] >= 2 for row in active)
        control = controls[load['id']]
        assert control['exact'] and control['route']['route'] == 'single-graph'
        assert control['captures_before'] == control['captures_after'] and control['fc_out_bound']
        assert control['outputs'] == load['reference_outputs']


def check_matched(result):
    assert len(result['matched_controls']) == 2
    matched = {row['id']: row for row in result['matched_controls']}
    for load in result['real_loads']:
        point = matched[load['id']]
        assert point['exact'] and point['prefix_exact'] and point['fc_out_bound']
        assert point['threshold'] == min(load['final']['generated']) and point['prefix_wall_s'] > 0
        assert point['replays_at_boundary'] == point['threshold'] - 1
        assert point['captures_before'] == point['captures_after']
        assert point['route']['route'] == 'single-graph' and point['route']['graph']['all_kv_fp32']
    return all(
        load['time_s'] <= 0.98 * matched[load['id']]['prefix_wall_s'] for load in result['real_loads'])


def check_embedding(result):
    assert result['status'] == 'completed' and result['decision'] == 'INCONCLUSIVE'
    check_candidate_partial(result)
    assert result['candidate_screen_signal'] == check_matched(result)
    return dict(offline_check='PASS', decision='INCONCLUSIVE',
                candidate_screen_signal=result['candidate_screen_signal'],
                limitation='Eight-round partial candidate and separately instrumented matched-progress control; no ABBA')


def matched_controls(cases, result, save, torch, root, device):
    from submission.solution import Solution as Control
    result['matched_controls'] = []
    control = Control(str(root / 'progen2/checkpoints/progen2-medium'),
                      str(root / 'progen2/tokenizer.json'), str(device))
    parameters_fp32 = all(p.dtype == torch.float32 for p in control.model.parameters())
    if not parameters_fp32:
        raise ValueError('Matched control parameters must be FP32')
    result['matched_precision'] = dict(parameters_fp32=parameters_fp32, tf32=torch.backends.cuda.matmul.allow_tf32,
                                       matmul=torch.get_float32_matmul_precision())
    if result['matched_precision']['tf32']:
        raise ValueError('Matched control TF32 must be disabled')
    save()
    for candidate in result['real_loads']:
        load = next(x for x in cases if x['id'] == candidate['id'])
        threshold = min(candidate['final']['generated'])
        control.reset()
        control.generate(load['warmup_prefixes'], load['new_tokens'])
        control.reset()
        torch.cuda.synchronize(device)
        if 'matched_loaded_libraries' not in result:
            from pathlib import Path
            from tools.run_multi_token_verification import file_sha
            maps = Path('/proc/self/maps').read_text()
            libraries = sorted({line.split()[-1] for line in maps.splitlines() if '/' in line and
                                any(key in line for key in ('rocblas', 'hipblas', 'progen_mlp_native'))})
            result['matched_loaded_libraries'] = [dict(path=name, sha256=file_sha(name)) for name in libraries]
            save()
        original, before = control._graph, control._capture_count
        if original is None or not 1 < threshold < load['new_tokens']:
            raise ValueError('Invalid Graph or progress threshold')

        class Counter:
            calls = 0
            boundary = None
            boundary_count = None

            def replay(self):
                original.replay()
                self.calls += 1
                if self.calls == threshold - 1:
                    torch.cuda.synchronize(device)
                    self.boundary = time.perf_counter() - started
                    self.boundary_count = self.calls

        proxy = Counter()
        control._graph = proxy
        try:
            started = time.perf_counter()
            outputs = control.generate(load['prefixes'], load['new_tokens'])
            torch.cuda.synchronize(device)
        finally:
            control._graph = original
        fc_bound = (getattr(control, '_fc_out_enabled', False) and
                    len(control._joined_parts) == len(control._fixed_fc_out) > 0 and
                    all(parts['fc_out'] is fn for parts, fn in zip(control._joined_parts, control._fixed_fc_out)))
        row = dict(id=load['id'], threshold=threshold, prefix_wall_s=proxy.boundary,
                   replays_at_boundary=proxy.boundary_count, captures_before=before,
                   captures_after=control._capture_count, route=control.route_diagnostics(),
                   fc_out_bound=fc_bound, exact=outputs == load['reference_outputs'],
                   prefix_exact=all(full.startswith(prefix) for full, prefix in zip(outputs, candidate['outputs'])))
        result['matched_controls'].append(row)
        save()
        print('EMBEDDING_CONTROL', row['id'], 'threshold=', threshold,
              'prefix_wall_s=', row['prefix_wall_s'], 'candidate_partial_s=', candidate['time_s'], flush=True)
        if not row['exact'] or not row['prefix_exact'] or not fc_bound or before != control._capture_count:
            raise ValueError('Matched control output or Graph gate failed')
    matched = {row['id']: row for row in result['matched_controls']}
    result['screen_rule'] = ('Both partial candidate times must be at least 2% below their separately '
                             'instrumented matched-progress control; screening only, not ABBA.')
    result['candidate_screen_signal'] = all(
        load['time_s'] <= 0.98 * matched[load['id']]['prefix_wall_s'] for load in result['real_loads'])
    save()
