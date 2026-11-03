"""Reference-assisted diagnostic only. Never import into a submission Solution."""
import math
import statistics
import time

from multi_token_verification.lookup import commit_rows


def oracle_plan(histories, reference_tokens, length, count, k):
    """Use offline answers only to draft. Target predictions remain authoritative."""
    generated = [len(history) - length for history in histories]
    active = [done < count for done in generated]
    candidates = [reference[done:done + min(k, count - done - 1)] if live else []
                  for reference, done, live in zip(reference_tokens, generated, active)]
    sizes = [1 + len(row) for row in candidates]
    width = max(sizes)
    return dict(active=active, candidates=candidates, sizes=sizes,
                inputs=[[history[-1]] + row + [0] * (width - size)
                        for history, row, size in zip(histories, candidates, sizes)],
                positions=[len(history) - 1 for history in histories])


def oracle_generate(solution, prefixes, count, reference_outputs, k, torch):
    """Diagnostic generation with real prefill, unchanged verifier, exact commit."""
    started = time.perf_counter()
    prefixes = solution._check_prefixes(prefixes)
    encoded = [solution.tokenizer.encode(prefix).ids for prefix in prefixes]
    batch, length = len(encoded), len(encoded[0])
    if (k not in (4, 8, 16, 32, 64) or count <= 1 or not length
            or any(len(row) != length for row in encoded) or length + count > solution.max_len):
        raise ValueError('Invalid Oracle diagnostic request')
    char_ids = {char: token for token, char in solution._output_chars.items()}
    if len(reference_outputs) != batch or any(len(row) != count for row in reference_outputs):
        raise ValueError('Oracle requires one full reference per diagnostic row')
    reference_tokens = [[char_ids[char] for char in row] for row in reference_outputs]
    metrics = dict(diagnostic_only=True, iterations=[], phases={})
    metrics['phases']['oracle_and_input_setup_wall_s'] = time.perf_counter() - started
    with torch.cuda.device(solution.device), torch.inference_mode(), solution._math():
        key = (batch, length + count)
        if solution._row_key != key or solution._verification_graph_key != key or solution._fallback_key != key:
            raise ValueError('Oracle diagnostic Graphs must be prepared before timing')
        if not solution._rows_clean:
            solution.reset()
        solution._rows_clean = False
        started = time.perf_counter()
        result = solution.model(input_ids=torch.tensor(encoded, dtype=torch.long, device=solution.device),
            use_cache=True, output_attentions=False, output_hidden_states=False, return_dict=True)
        for layer, (key, value) in enumerate(result.past_key_values):
            solution._row_keys[layer][:, :, :length].copy_(key)
            solution._row_values[layer][:, :, :length].copy_(value)
        logits = result.logits[:, -1].index_select(-1, solution.allowed_ids)
        first = solution.allowed_ids[logits.argmax(dim=-1)].cpu().tolist()
        histories = [row + [token] for row, token in zip(encoded, first)]
        del result, logits
        metrics['phases']['prefill_and_initial_state_wall_s'] = time.perf_counter() - started
        metrics['prefill_first_exact'] = first == [row[0] for row in reference_tokens]
        started = time.perf_counter()
        while any(len(row) - length < count for row in histories):
            iteration_started = time.perf_counter()
            plan = oracle_plan(histories, reference_tokens, length, count, k)
            lookup_s = time.perf_counter() - iteration_started
            launched = time.perf_counter()
            inputs = torch.tensor(plan['inputs'], dtype=torch.long, device=solution.device)
            positions = torch.tensor(plan['positions'], dtype=torch.long, device=solution.device)
            sizes = torch.tensor(plan['sizes'], dtype=torch.long, device=solution.device)
            predicted, width = solution.verification_predictions(inputs, positions, sizes)
            enqueue_s = time.perf_counter() - launched
            sync_started = time.perf_counter()
            actual = predicted.cpu().tolist()
            sync_s = time.perf_counter() - sync_started
            managed = time.perf_counter()
            rows = commit_rows(histories, plan, actual, length)
            metrics['iterations'].append(dict(rows=rows, execution_width=width,
                oracle_lookup_wall_s=lookup_s, model_enqueue_wall_s=enqueue_s,
                download_sync_wall_s=sync_s, management_wall_s=time.perf_counter() - managed,
                verification_wall_s=enqueue_s + sync_s,
                iteration_wall_s=time.perf_counter() - iteration_started))
        metrics['phases']['decode_wall_s'] = time.perf_counter() - started
        metrics.update(generated=[len(row) - length for row in histories],
                       logical_kv_lengths=[len(row) - 1 for row in histories],
                       kv_fp32=all(t.dtype == torch.float32 for t in (*solution._row_keys, *solution._row_values)))
    outputs = [''.join(solution._output_chars[int(token)] for token in row[length:]) for row in histories]
    return outputs, metrics


def summarize_oracle(metrics, count, k):
    iterations = metrics['iterations']
    active = [row for item in iterations for row in item['rows'] if row['active']]
    by_width = []
    for width in sorted({item['execution_width'] for item in iterations}):
        current = [item for item in iterations if item['execution_width'] == width]
        by_width.append(dict(width=width, calls=len(current),
            mean_verification_wall_ms=1000 * statistics.mean(item['verification_wall_s'] for item in current)))
    return dict(target_calls=1 + len(iterations), prefill_calls=1, verification_calls=len(iterations),
                original_target_calls=count, ideal_verification_calls=math.ceil((count - 1) / (k + 1)),
                perfect=metrics['prefill_first_exact'] and all(row['accepted'] == row['candidates'] for row in active),
                mean_accepted_candidates=statistics.mean(row['accepted'] for row in active),
                mean_advanced_per_active_row=statistics.mean(row['advanced'] for row in active),
                mean_verification_wall_ms=1000 * statistics.mean(item['verification_wall_s'] for item in iterations),
                mean_iteration_wall_ms=1000 * statistics.mean(item['iteration_wall_s'] for item in iterations),
                oracle_lookup_wall_s=sum(item['oracle_lookup_wall_s'] for item in iterations),
                management_wall_s=sum(item['management_wall_s'] for item in iterations),
                download_sync_wall_s=sum(item['download_sync_wall_s'] for item in iterations),
                verification_by_width=by_width,
                phases=metrics['phases'])


def compare_oracle(k, baseline, candidate, calls):
    return dict(k=k, integration_s=baseline, oracle_s=candidate,
        reduction_percent=100 * (1 - candidate / baseline), target_60_percent_met=candidate <= .4 * baseline,
        extra_draft_budget_to_break_even_s=baseline - candidate,
        extra_draft_budget_to_break_even_ms_per_iteration=1000 * (baseline - candidate) / calls,
        extra_draft_budget_for_60_percent_s=.4 * baseline - candidate,
        extra_draft_budget_for_60_percent_ms_per_iteration=1000 * (.4 * baseline - candidate) / calls,
        oracle_verdict='DRAFT_HEADROOM' if candidate < baseline else 'VERIFIER_COST_LIMITED')


def check_oracle(result):
    from multi_token_verification.adaptive import graph_width

    assert result['status'] == 'completed' and result['decision'] == 'INCONCLUSIVE'
    assert result['diagnostic_only'] is True and result['production_eligible'] is False
    assert result['precision']['parameters_fp32'] and not result['precision']['tf32']
    assert result['precision']['matmul'] == 'highest'
    assert len(result['oracle_loads']) == 4
    ks = result.get('oracle_ks', [4, 8, 16])
    assert ks in ([4, 8, 16], [16, 32, 64])
    assert {row['k'] for row in result['oracle_totals']} == set(ks)
    for load in result['oracle_loads']:
        assert load['baseline']['exact'] and load['baseline']['outputs'] == load['reference_outputs']
        assert [row['k'] for row in load['screen']] == ks
        assert [row['k'] for row in load['warmups']] == ks
        assert all(row['exact'] and row['perfect'] for row in load['warmups'])
        samples = load['screen'] + [row for row in load['alternating'] if row['variant'] == 'oracle']
        for sample in samples:
            assert sample['diagnostic_only'] and sample['exact'] and sample['time_s'] > 0
            assert sample['outputs'] == load['reference_outputs']
            metrics, k = sample['metrics'], sample['k']
            summary = summarize_oracle(metrics, load['count'], k)
            assert summary == sample['summary'] and summary['perfect']
            assert summary['verification_calls'] == summary['ideal_verification_calls']
            assert metrics['kv_fp32'] and metrics['generated'] == [load['count']] * load['batch']
            assert metrics['logical_kv_lengths'] == [load['length'] + load['count'] - 1] * load['batch']
            generated = 1
            for iteration in metrics['iterations']:
                candidates = min(k, load['count'] - generated - 1)
                assert iteration['execution_width'] == graph_width(candidates + 1)
                generated += candidates + 1
                assert len(iteration['rows']) == load['batch']
                for row in iteration['rows']:
                    assert row == dict(active=True, candidates=candidates, accepted=candidates,
                                      advanced=candidates + 1, generated=generated,
                                      logical_kv_length=load['length'] + generated - 1)
            assert generated == load['count']
        assert load['comparisons'] == [compare_oracle(sample['k'], load['baseline']['time_s'], sample['time_s'],
            sample['summary']['verification_calls']) for sample in load['screen']]
        best = min(load['screen'], key=lambda row: row['time_s'])
        repeat = not result.get('oracle_wide', False) and best['time_s'] <= .98 * load['baseline']['time_s']
        assert len(load['alternating']) == (4 if repeat else 0)
        if repeat:
            assert [row['variant'] for row in load['alternating']] == ['integration', 'oracle', 'oracle', 'integration']
            for sample in load['alternating']:
                assert sample['exact'] and sample['outputs'] == load['reference_outputs']
                if sample['variant'] == 'oracle':
                    assert sample['k'] == best['k']
            alternating = load['alternating']
            baseline = statistics.mean(alternating[i]['time_s'] for i in (0, 3))
            candidate = statistics.mean(alternating[i]['time_s'] for i in (1, 2))
            assert load['repeat_comparison'] == dict(
                compare_oracle(best['k'], baseline, candidate, best['summary']['verification_calls']),
                both_pairs_positive=all(alternating[p]['time_s'] < alternating[a]['time_s']
                                        for a, p in ((0, 1), (3, 2))))
    baseline_total = sum(load['baseline']['time_s'] for load in result['oracle_loads'])
    for total in result['oracle_totals']:
        candidate_total = sum(next(sample['time_s'] for sample in load['screen'] if sample['k'] == total['k'])
                              for load in result['oracle_loads'])
        assert total == dict(k=total['k'], integration_s=baseline_total, oracle_s=candidate_total,
                             reduction_percent=100 * (1 - candidate_total / baseline_total), diagnostic_only=True)
    return dict(offline_check='PASS', diagnostic_only=True, decision='INCONCLUSIVE',
                oracle_totals=result['oracle_totals'],
                loads=[dict(load=row['id'], comparisons=row['comparisons'],
                            repeat=row.get('repeat_comparison')) for row in result['oracle_loads']])


def oracle_screen(solution, cases, result, save, torch, contest, wide=False):
    from multi_token_verification.solution import Control

    ks = (16, 32, 64) if wide else (4, 8, 16)
    if wide:
        solution.verification_padding = 64
    result.update(diagnostic_only=True, production_eligible=False, decision='INCONCLUSIVE', oracle_loads=[],
                  oracle_ks=list(ks), oracle_wide=wide,
                  oracle_totals=[], scope='Perfect-Draft Oracle, reference-assisted diagnostic on four loads',
                  timing='Synchronized complete diagnostic generation. Real prefill, Oracle table construction, '
                         'lookup, target Graph execution, download, exact commit and output conversion included. '
                         'Reset, Graph preparation and reference file loading outside timers.',
                  limitations=['References are intentionally used for diagnostic proposals. These are not submission results.',
                               'No real Draft network is run. Headroom assumes perfect acceptance and unchanged target cost.',
                               'Verification wall includes host submission and prediction download waiting.',
                               'All loads use the existing row-position-aware fixed Graph verifier, including its B1 bucket.'],
                  promotion='Best K per load repeats A/Oracle/Oracle/A if screen reduction >=2%. '
                            'Oracle can never be promoted to PERFORMANCE_CANDIDATE.')
    if wide:
        result['promotion'] = 'K16/32/64 single complete screen only. ORACLE_ONLY; review before profiling or optimization.'
    save()
    for load in cases:
        batch, length, count = load['batch_size'], load['prefix_tokens'], load['new_tokens']
        row = dict(id=load['id'], batch=batch, length=length, count=count,
                   reference_outputs=load['reference_outputs'], warmups=[], screen=[], alternating=[], comparisons=[])
        result['oracle_loads'].append(row)
        started = time.perf_counter()
        warmup_reference = Control.generate(solution, load['warmup_prefixes'], count)
        torch.cuda.synchronize(solution.device)
        row['preparation'] = dict(warmup_reference_wall_s=time.perf_counter() - started,
                                  warmup_reference_source='Target generation on warmup prefixes')
        contest.validate_outputs(warmup_reference, batch, count)
        started = time.perf_counter()
        solution.prepare_fallback(batch, length + count)
        solution.prepare_verification_graphs(batch, length + count, all_buckets=False,
            widths=(5, 9, 17, 33, 65) if wide else (5, 9, 17))
        row['preparation']['graph_wall_s'] = time.perf_counter() - started
        save()

        def sample(variant, k=None, warmup=False):
            prefixes = load['warmup_prefixes'] if warmup else load['prefixes']
            reference = warmup_reference if warmup else load['reference_outputs']
            solution.reset()
            torch.cuda.synchronize(solution.device)
            started = time.perf_counter()
            if variant == 'integration':
                outputs = Control.generate(solution, prefixes, count)
                metrics = None
            else:
                outputs, metrics = oracle_generate(solution, prefixes, count, reference, k, torch)
            torch.cuda.synchronize(solution.device)
            elapsed = time.perf_counter() - started
            outputs = contest.validate_outputs(outputs, batch, count)
            measured = dict(variant=variant, k=k, time_s=elapsed, outputs=outputs, exact=outputs == reference,
                            tokens_per_s=batch * count / elapsed, diagnostic_only=variant == 'oracle')
            if metrics is not None:
                measured.update(metrics=metrics, summary=summarize_oracle(metrics, count, k))
            print('ORACLE_DIAGNOSTIC load=%s variant=%s K=%s warmup=%s full_s=%.6f exact=%s perfect=%s' %
                  (load['id'], variant, k, warmup, elapsed, measured['exact'],
                   measured.get('summary', {}).get('perfect')), flush=True)
            if metrics is not None:
                summary = measured['summary']
                print('ORACLE_TARGET load=%s K=%d warmup=%s calls=%d accepted=%.3f advanced=%.3f '
                      'verify_wall_ms=%.3f prefill_s=%.6f decode_s=%.6f' %
                      (load['id'], k, warmup, summary['target_calls'], summary['mean_accepted_candidates'],
                       summary['mean_advanced_per_active_row'], summary['mean_verification_wall_ms'],
                       metrics['phases']['prefill_and_initial_state_wall_s'], metrics['phases']['decode_wall_s']), flush=True)
            return measured

        for k in ks:
            warmup = sample('oracle', k, warmup=True)
            row['warmups'].append(dict(k=k, exact=warmup['exact'], perfect=warmup['summary']['perfect']))
            save()
            if not warmup['exact'] or not warmup['summary']['perfect']:
                row['failed_warmup'] = warmup
                save()
                raise ValueError('Oracle warmup failed the exact/perfect gate')
        row['baseline'] = sample('integration')
        save()
        if not row['baseline']['exact']:
            raise ValueError('Current integration full output gate failed')
        for k in ks:
            measured = sample('oracle', k)
            row['screen'].append(measured)
            save()
            if not measured['exact'] or not measured['summary']['perfect']:
                raise ValueError('Oracle output or perfect acceptance gate failed')
            baseline, candidate = row['baseline']['time_s'], measured['time_s']
            calls = measured['summary']['verification_calls']
            row['comparisons'].append(compare_oracle(k, baseline, candidate, calls))
            save()
        best = min(row['screen'], key=lambda measured: measured['time_s'])
        if wide:
            control = row['screen'][0]['time_s']
            row['relative_to_k16'] = [dict(k=sample['k'], time_s=sample['time_s'],
                reduction_percent=100 * (1 - sample['time_s'] / control)) for sample in row['screen']]
            print('ORACLE_WIDE_SUMMARY load=%s %s' % (row['id'], row['relative_to_k16']), flush=True)
            save()
        if not wide and best['time_s'] <= .98 * row['baseline']['time_s']:
            for variant in ('integration', 'oracle', 'oracle', 'integration'):
                measured = sample(variant, best['k'] if variant == 'oracle' else None)
                row['alternating'].append(measured)
                save()
                if not measured['exact'] or (variant == 'oracle' and not measured['summary']['perfect']):
                    raise ValueError('Oracle alternating exact/perfect gate failed')
            alternating = row['alternating']
            baseline = statistics.mean(alternating[i]['time_s'] for i in (0, 3))
            candidate = statistics.mean(alternating[i]['time_s'] for i in (1, 2))
            row['repeat_comparison'] = dict(compare_oracle(best['k'], baseline, candidate,
                                                          best['summary']['verification_calls']),
                both_pairs_positive=all(alternating[p]['time_s'] < alternating[a]['time_s'] for a, p in ((0, 1), (3, 2))))
            save()
    baseline_total = sum(row['baseline']['time_s'] for row in result['oracle_loads'])
    for k in ks:
        candidate = sum(next(sample['time_s'] for sample in row['screen'] if sample['k'] == k)
                        for row in result['oracle_loads'])
        result['oracle_totals'].append(dict(k=k, integration_s=baseline_total, oracle_s=candidate,
            reduction_percent=100 * (1 - candidate / baseline_total), diagnostic_only=True))
    save()
