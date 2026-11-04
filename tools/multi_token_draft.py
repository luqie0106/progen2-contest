"""Bounded legal request-local history Draft probe. No reference access in generation."""
import math
import statistics
import time

from multi_token_verification.history import HistoryCandidates, history_plan
from multi_token_verification.lookup import commit_rows


def percentile(values, fraction):
    return sorted(values)[max(0, math.ceil(len(values) * fraction) - 1)]


def draft_generate(solution, prefixes, count, torch, max_rounds=8):
    encoded = [solution.tokenizer.encode(prefix).ids for prefix in prefixes]
    batch, length = len(encoded), len(encoded[0])
    caches = [HistoryCandidates(solution._output_chars) for _ in encoded]
    iterations = []
    with torch.cuda.device(solution.device), torch.inference_mode(), solution._math():
        solution._rows_clean = False
        result = solution.model(input_ids=torch.tensor(encoded, dtype=torch.long, device=solution.device),
                                use_cache=True, return_dict=True)
        for layer, (key, value) in enumerate(result.past_key_values):
            solution._row_keys[layer][:, :, :length].copy_(key)
            solution._row_values[layer][:, :, :length].copy_(value)
        logits = result.logits[:, -1].index_select(-1, solution.allowed_ids)
        first = solution.allowed_ids[logits.argmax(dim=-1)].cpu().tolist()
        histories = [row + [token] for row, token in zip(encoded, first)]
        del result, logits
        for _ in range(max_rounds):
            if all(len(row) - length == count for row in histories):
                break
            start = time.perf_counter()
            plan = history_plan(histories, caches, length, count, [64] * batch)
            draft_s = time.perf_counter() - start
            start = time.perf_counter()
            prediction, width = solution.verification_predictions(
                torch.tensor(plan['inputs'], dtype=torch.long, device=solution.device),
                torch.tensor(plan['positions'], dtype=torch.long, device=solution.device),
                torch.tensor(plan['sizes'], dtype=torch.long, device=solution.device))
            actual = prediction.cpu().tolist()
            verify_s = time.perf_counter() - start
            start = time.perf_counter()
            rows = commit_rows(histories, plan, actual, length)
            iterations.append(dict(rows=rows, width=width, draft_s=draft_s,
                                   verification_s=verify_s, commit_s=time.perf_counter() - start))
    outputs = [''.join(solution._output_chars[token] for token in row[length:]) for row in histories]
    return outputs, iterations


def summarize(iterations, batch, count):
    active = [row for item in iterations for row in item['rows'] if row['active']]
    accepted = [row['accepted'] for row in active]
    per_row = []
    for index in range(batch):
        rows = [item['rows'][index] for item in iterations if item['rows'][index]['active']]
        per_row.append(dict(row=index, accepted=[row['accepted'] for row in rows],
                            advanced=sum(row['advanced'] for row in rows),
                            generated=iterations[-1]['rows'][index]['generated']))
    wall = sum(item['draft_s'] + item['verification_s'] + item['commit_s'] for item in iterations)
    slowest = min(row['advanced'] for row in per_row)
    return dict(mean_accepted=statistics.mean(accepted),
                mean_advanced=statistics.mean(row['advanced'] for row in active),
                p50=percentile(accepted, .5), p90=percentile(accepted, .9), p99=percentile(accepted, .99),
                mean_draft_ms=1000 * statistics.mean(item['draft_s'] for item in iterations),
                verification_s=sum(item['verification_s'] for item in iterations),
                commit_s=sum(item['commit_s'] for item in iterations), per_row=per_row,
                observed_decode_s=wall, slowest_row_advanced=slowest,
                estimated_decode_s=wall * (count - 1) / slowest,
                estimate_basis='Constant observed round cost and slowest-row progress; not full generation performance')


def check_draft(result):
    assert result['status'] == 'completed' and result['decision'] == 'INCONCLUSIVE'
    assert result['precision']['parameters_fp32'] and not result['precision']['tf32']
    assert len(result['draft_probes']) == 2
    for load in result['draft_probes']:
        assert load['exact'] and 1 <= len(load['iterations']) <= 8
        assert summarize(load['iterations'], load['batch'], load['count']) == load['summary']
        generated = [1] * load['batch']
        for item in load['iterations']:
            for index, row in enumerate(item['rows']):
                assert 0 <= row['accepted'] <= row['candidates'] <= 64
                assert row['advanced'] == (row['accepted'] + 1 if row['active'] else 0)
                generated[index] += row['advanced']
                assert row['generated'] == generated[index] <= load['count']
                assert row['logical_kv_length'] == load['length'] + generated[index] - 1
        assert [len(row) for row in load['outputs']] == generated
    return dict(offline_check='PASS', decision='INCONCLUSIVE', scope='Bounded legal Draft, not complete performance')


def draft_screen(solution, cases, result, save, torch):
    result.update(draft_probes=[], decision='INCONCLUSIVE',
                  scope='Eight-round legal history Draft probe on Load2/3; no Oracle proposals')
    solution.verification_padding = 64
    for load in cases:
        batch, length, count = load['batch_size'], load['prefix_tokens'], load['new_tokens']
        if batch == 1 or length != 32:
            continue
        solution.prepare_fallback(batch, length + count)
        solution.prepare_verification_graphs(batch, length + count, all_buckets=False,
                                             widths=(5, 9, 17, 33, 65))
        solution.reset()
        # Input-independent Graph warmup is above; probe uses real request input.
        torch.cuda.synchronize(solution.device)
        outputs, iterations = draft_generate(solution, load['prefixes'], count, torch)
        # References enter only after generation, solely for correctness.
        exact = all(output == reference[:len(output)] for output, reference in zip(outputs, load['reference_outputs']))
        row = dict(id=load['id'], batch=batch, length=length, count=count, outputs=outputs,
                   exact=exact, iterations=iterations, summary=summarize(iterations, batch, count))
        result['draft_probes'].append(row)
        save()
        print('LEGAL_DRAFT', row['id'], 'exact=', exact, row['summary'], flush=True)
        if not exact:
            raise ValueError('Legal Draft independent-row exact prefix gate failed')
