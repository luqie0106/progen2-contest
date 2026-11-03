"""Four-load Gate 2/3 operations for the single multi-token experiment runner."""
import statistics
import time


def check_metrics(metrics, batch, length, count, k):
    assert metrics['kv_fp32']
    if batch == 1:
        assert metrics['generated'] == count
        assert metrics['logical_kv_length'] == length + count - 1
        rows = [[item] for item in metrics['iterations']]
    else:
        assert metrics['generated'] == [count] * batch
        assert metrics['logical_kv_lengths'] == [length + count - 1] * batch
        rows = [item['rows'] for item in metrics['iterations']]
    positions = [length] * batch
    advances = [0] * batch
    for iteration in rows:
        assert len(iteration) == batch
        for row, item in enumerate(iteration):
            active = item.get('active', True)
            assert 0 <= item['accepted'] <= item['candidates'] <= k
            assert item['advanced'] == item['accepted'] + int(active)
            positions[row] += item['advanced']
            advances[row] += item['advanced']
            assert item['logical_kv_length'] == positions[row]
    assert advances == [count - 1] * batch


def summarize(metrics, batch, count):
    iterations = metrics['iterations']
    active = [row for item in iterations for row in item.get('rows', [item]) if row.get('active', True)]
    rows = dict(model_calls=1 + len(iterations), decode_calls=len(iterations), original_model_calls=count,
                mean_accepted_candidates=statistics.mean(row['accepted'] for row in active),
                mean_advanced_per_active_row=statistics.mean(row['advanced'] for row in active),
                mean_advanced_per_batch_iteration=(count - 1) / len(iterations),
                no_candidate_row_iterations=sum(row['candidates'] == 0 for row in active),
                lookup_wall_s=sum(row['lookup_wall_s'] for row in iterations),
                download_sync_wall_s=sum(row['download_sync_wall_s'] for row in iterations),
                management_enqueue_wall_s=sum(row['management_enqueue_wall_s'] for row in iterations),
                phases=metrics['phases'])
    if batch > 1:
        rows['useful_input_fraction'] = (sum(row['useful_input_positions'] for row in iterations)
                                         / sum(row['matrix_rows'] for row in iterations))
        rows['independent_progress_observed'] = any(
            len({row['generated'] for row in item['rows']}) > 1 for item in iterations)
    return rows


def check_full(result):
    assert result['status'] == 'completed'
    assert result['precision']['parameters_fp32'] and not result['precision']['tf32']
    assert result['precision']['matmul'] == 'highest'
    assert len(result['loads']) == 4
    assert len(result['totals']) == 3
    assert len(result['row_position_checks']) == 3
    assert all(row['exact'] for row in result['row_position_checks'])
    assert len(result['lifecycle']) == 5 and all(row['exact'] for row in result['lifecycle'])
    for load in result['loads']:
        assert {row['k'] for row in load['screen'] if row['side'] == 'C'} == {4, 8, 16}
        for sample in load['screen'] + load['alternating'] + load['diagnostics']:
            assert sample['exact'] and sample['time_s'] > 0
            assert sample['outputs'] == load['reference']
            if sample['side'] == 'C':
                check_metrics(sample['metrics'], load['batch'], load['length'], load['count'], sample['k'])
    if result['decision'] == 'PERFORMANCE_CANDIDATE':
        assert all(len(load['alternating']) == 4 and load['paired_pass'] for load in result['loads'])
        assert result['paired_total']['candidate_s'] < result['paired_total']['baseline_s']
    return dict(offline_check='PASS', decision=result['decision'], totals=result['totals'])


def row_position_check(solution, load, torch, single_verifier=None, batch_verifier=None):
    """Mixed offsets/widths and nonzero discarded KV vs sequential FP32 model."""
    device = solution.device
    encoded = [solution.tokenizer.encode(prefix).ids for prefix in load['prefixes']]
    batch, capacity = len(encoded), load['prefix_tokens'] + load['new_tokens']
    solution._allocate_rows(batch, capacity)
    contexts, pasts, forced, positions = [], [], [], []
    widths = (1, 5, 9, 17)
    with torch.inference_mode(), solution._math():
        for tensor in (*solution._row_keys, *solution._row_values):
            tensor.fill_(0.125)
        solution._rows_clean = False
        for row, prompt in enumerate(encoded):
            extra = (0, 1, 3, 7)[row % 4]
            context = prompt + (prompt[-extra:] if extra else [])
            prefill = solution.model(input_ids=torch.tensor([context], dtype=torch.long, device=device),
                                     use_cache=True, return_dict=True)
            logits = prefill.logits[:, -1].index_select(-1, solution.allowed_ids)
            pending = int(solution.allowed_ids[logits.argmax(dim=-1)].item())
            width = widths[row % 4]
            forced.append([pending] + (prompt[-(width - 1):] if width > 1 else []))
            contexts.append(context)
            positions.append(len(context))
            pasts.append(prefill.past_key_values)
            for layer, (key, value) in enumerate(prefill.past_key_values):
                solution._row_keys[layer][row:row + 1, :, :len(context)].copy_(key)
                solution._row_values[layer][row:row + 1, :, :len(context)].copy_(value)
        padded = [row + [0] * (max(widths) - len(row)) for row in forced]
        parallel = solution._verify_rows(torch.tensor(padded, dtype=torch.long, device=device),
            torch.tensor(positions, dtype=torch.long, device=device),
            torch.tensor([len(row) for row in forced], dtype=torch.long, device=device)).cpu().tolist()
        graph_parallel = None
        if batch_verifier is not None:
            graph_parallel = batch_verifier(torch.tensor(padded, dtype=torch.long, device=device),
                torch.tensor(positions, dtype=torch.long, device=device),
                torch.tensor([len(row) for row in forced], dtype=torch.long, device=device)).cpu().tolist()
        single = None
        if single_verifier is not None:
            single = single_verifier(
                torch.tensor([[row[0]] for row in forced], dtype=torch.long, device=device),
                torch.tensor(positions, dtype=torch.long, device=device)).cpu().tolist()
        sequential = []
        for inputs, past in zip(forced, pasts):
            predictions = []
            for token in inputs:
                step = solution.model(input_ids=torch.tensor([[token]], dtype=torch.long, device=device),
                                      past_key_values=past, use_cache=True, return_dict=True)
                logits = step.logits[:, -1].index_select(-1, solution.allowed_ids)
                predictions.append(int(solution.allowed_ids[logits.argmax(dim=-1)].item()))
                past = step.past_key_values
            sequential.append(predictions)
        parallel = [predictions[:len(inputs)] for predictions, inputs in zip(parallel, forced)]
        solution.reset()
    single_exact = single is None or single == [[row[0]] for row in sequential]
    graph_exact = graph_parallel is None or [row[:len(inputs)] for row, inputs in zip(graph_parallel, forced)] == sequential
    return dict(load=load['id'], positions=positions, widths=[len(row) for row in forced],
                forced_inputs=forced, parallel=parallel, sequential=sequential,
                single_graph=single, single_graph_exact=single_exact,
                graph_parallel=graph_parallel, graph_parallel_exact=graph_exact,
                exact=parallel == sequential and single_exact and graph_exact, discarded_kv_fill=0.125)


def full_screen(solution, cases, result, save, torch, contest):
    from multi_token_verification.solution import Control

    result.update(scope='Gate 2/3, four complete loads, K=4/8/16', loads=[], lifecycle=[],
                  row_position_checks=[], totals=[], decision='INCONCLUSIVE',
                  promotion_rule='Uniform K. Total reduction >=2% advances to A/C/C/A. '
                                 'Both mirrored pairs must improve every load for PERFORMANCE_CANDIDATE.')

    def generate(side, prefixes, count, k):
        solution.candidate_k = k
        return Control.generate(solution, prefixes, count) if side == 'A' else solution.generate(prefixes, count)

    def sample(load, side, k):
        solution.reset()
        torch.cuda.synchronize(solution.device)
        started = time.perf_counter()
        outputs = generate(side, load['prefixes'], load['new_tokens'], k)
        torch.cuda.synchronize(solution.device)
        elapsed = time.perf_counter() - started
        outputs = contest.validate_outputs(outputs, load['batch_size'], load['new_tokens'])
        row = dict(side=side, k=k if side == 'C' else None, time_s=elapsed, outputs=outputs,
                   exact=outputs == load['reference_outputs'],
                   tokens_per_s=load['batch_size'] * load['new_tokens'] / elapsed)
        if side == 'C':
            row['metrics'] = solution.take_metrics()
            check_metrics(row['metrics'], load['batch_size'], load['prefix_tokens'], load['new_tokens'], k)
            row['summary'] = summarize(row['metrics'], load['batch_size'], load['new_tokens'])
        print(f'{load["id"]} {side} K={row["k"]} {elapsed:.6f}s exact={row["exact"]}', flush=True)
        return row

    def require_exact(row):
        if not row['exact']:
            raise ValueError('Full model Token gate failed')

    for load in cases:
        batch, length, count = (load[key] for key in ('batch_size', 'prefix_tokens', 'new_tokens'))
        row = dict(id=load['id'], batch=batch, length=length, count=count, reference=load['reference_outputs'],
                   screen=[], alternating=[], diagnostics=[])
        result['loads'].append(row)
        save()
        if batch > 1:
            solution.prepare_rows(batch, length + count)
        generate('A', load['warmup_prefixes'], count, 16)
        for k in (16, 8, 4):
            generate('C', load['warmup_prefixes'], count, k)
        for side, k in (('A', 16), ('C', 16), ('C', 8), ('C', 4)):
            sample_row = sample(load, side, k)
            row['screen'].append(sample_row)
            save()
            require_exact(sample_row)
        if batch > 1:
            position_check = row_position_check(solution, load, torch)
            result['row_position_checks'].append(position_check)
            save()
            require_exact(position_check)

    # Five calls without caller reset exercise reuse, changed prompts and shape.
    b8 = next(load for load in cases if load['batch_size'] == 8)
    long_prompt = max(cases, key=lambda load: load['prefix_tokens'])
    requests = ((b8, False), (b8, True), (b8, False), (long_prompt, False), (b8, False))
    for load, warmup in requests:
        prefixes = load['warmup_prefixes'] if warmup else load['prefixes']
        expected = generate('A', prefixes, 8, 16)
        # C is called twice consecutively so the second result tests its own
        # discarded KV state, independent of A's reset/initialization behavior.
        generate('C', prefixes, 8, 16)
        outputs = generate('C', prefixes, 8, 16)
        row = dict(load=load['id'], warmup=warmup, exact=outputs == expected,
                   outputs=outputs, expected=expected)
        result['lifecycle'].append(row)
        save()
        require_exact(row)

    baseline = sum(load['screen'][0]['time_s'] for load in result['loads'])
    for k in (4, 8, 16):
        total = sum(next(row['time_s'] for row in load['screen'] if row['side'] == 'C' and row['k'] == k)
                    for load in result['loads'])
        result['totals'].append(dict(k=k, baseline_s=baseline, candidate_s=total,
                                     reduction_percent=100 * (1 - total / baseline)))
    best = min(result['totals'], key=lambda row: row['candidate_s'])
    result['selected_k'] = best['k']
    save()
    if best['reduction_percent'] < 2:
        result['decision'] = 'NO_GAIN'
        return

    paired_pass = True
    for load, evidence in zip(cases, result['loads']):
        # Rewarm the existing Graph at this shape before the alternating timer.
        generate('A', load['warmup_prefixes'], load['new_tokens'], best['k'])
        generate('C', load['warmup_prefixes'], load['new_tokens'], best['k'])
        for side in ('A', 'C', 'C', 'A'):
            row = sample(load, side, best['k'])
            evidence['alternating'].append(row)
            save()
            require_exact(row)
        a1, c1, c2, a2 = evidence['alternating']
        evidence['paired_pass'] = c1['time_s'] < a1['time_s'] and c2['time_s'] < a2['time_s']
        evidence['paired_reduction_percent'] = 100 * (1 - (c1['time_s'] + c2['time_s']) / (a1['time_s'] + a2['time_s']))
        paired_pass &= evidence['paired_pass']
        solution.profile_iterations = True
        try:
            diagnostic = sample(load, 'C', best['k'])
            evidence['diagnostics'].append(diagnostic)
            save()
            require_exact(diagnostic)
        finally:
            solution.profile_iterations = False
    a_total = sum(statistics.mean(row['time_s'] for row in load['alternating'] if row['side'] == 'A')
                  for load in result['loads'])
    c_total = sum(statistics.mean(row['time_s'] for row in load['alternating'] if row['side'] == 'C')
                  for load in result['loads'])
    result['paired_total'] = dict(baseline_s=a_total, candidate_s=c_total,
                                  reduction_percent=100 * (1 - c_total / a_total))
    result['decision'] = 'PERFORMANCE_CANDIDATE' if paired_pass else 'NO_GAIN'
