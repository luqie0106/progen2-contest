"""Bounded full-model prompt-mean embedding Draft and matched controls."""
import time


def check_embedding(result):
    assert result['status'] == 'completed' and result['decision'] == 'INCONCLUSIVE'
    assert result['precision']['parameters_fp32'] and not result['precision']['tf32']
    assert len(result['real_loads']) == len(result['real_controls']) == len(result['matched_controls']) == 2
    matched = {row['id']: row for row in result['matched_controls']}
    controls = {row['id']: row for row in result['real_controls']}
    for load in result['real_loads']:
        assert load['exact'] and load['kv_fp32'] and len(load['iterations']) == 8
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
        control, point = controls[load['id']], matched[load['id']]
        assert control['exact'] and control['route']['route'] == 'single-graph'
        assert point['exact'] and point['prefix_exact'] and point['fc_out_bound']
        assert point['threshold'] == min(generated) and point['prefix_wall_s'] > 0
        assert point['replays_at_boundary'] == point['threshold'] - 1
        assert point['captures_before'] == point['captures_after']
        assert point['route']['route'] == 'single-graph' and point['route']['graph']['all_kv_fp32']
    assert result['candidate_screen_signal'] == all(
        load['time_s'] <= 0.98 * matched[load['id']]['prefix_wall_s'] for load in result['real_loads'])
    return dict(offline_check='PASS', decision='INCONCLUSIVE',
                candidate_screen_signal=result['candidate_screen_signal'],
                limitation='Eight-round partial candidate and separately instrumented matched-progress control; no ABBA')


def embedding_screen(solution, cases, result, save, torch, root, device):
    from tools.multi_token_real import real_screen
    from submission.solution import Solution as Control
    solution.embedding_probe = True
    real_screen(solution, cases, result, save, torch)
    result['matched_controls'] = []
    control = Control(str(root / 'progen2/checkpoints/progen2-medium'),
                      str(root / 'progen2/tokenizer.json'), str(device))
    if not all(p.dtype == torch.float32 for p in control.model.parameters()):
        raise ValueError('Matched control parameters must be FP32')
    for candidate in result['real_loads']:
        load = next(x for x in cases if x['id'] == candidate['id'])
        threshold = min(candidate['final']['generated'])
        control.reset()
        control.generate(load['warmup_prefixes'], load['new_tokens'])
        control.reset()
        torch.cuda.synchronize(device)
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
