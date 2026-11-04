"""Same-K64 Oracle A/C screen for a wide joined-projection GEMM candidate."""
import time

from tools.multi_token_oracle import oracle_generate, summarize_oracle


def check_compute(result):
    assert result['status'] == 'completed' and result['decision'] == 'INCONCLUSIVE'
    assert result['diagnostic_only'] and not result['production_eligible']
    assert result['precision']['parameters_fp32'] and not result['precision']['tf32']
    assert len(result['compute_loads']) == 2
    for load in result['compute_loads']:
        assert [sample['variant'] for sample in load['samples']] == ['aten', 'compiled-joined']
        for sample in load['samples']:
            assert sample['exact'] and sample['time_s'] > 0
            assert sample['outputs'] == load['reference_outputs']
            metrics = sample['metrics']
            summary = summarize_oracle(metrics, load['count'], 64)
            assert summary == sample['summary'] and summary['perfect']
            assert summary['verification_calls'] == summary['ideal_verification_calls']
            assert metrics['kv_fp32']
            assert metrics['logical_kv_lengths'] == [load['length'] + load['count'] - 1] * load['batch']
        a, c = (sample['time_s'] for sample in load['samples'])
        assert load['reduction_percent'] == 100 * (1 - c / a)
    return dict(offline_check='PASS', scope='ORACLE_ONLY same-K64 compute screen',
                loads=[dict(id=load['id'], reduction_percent=load['reduction_percent'])
                       for load in result['compute_loads']])


def compute_screen(solution, cases, result, save, torch):
    result.update(diagnostic_only=True, production_eligible=False, decision='INCONCLUSIVE', compute_loads=[],
                  scope='ORACLE_ONLY K64 ATen versus max-autotuned joined GEMM on Load2/3',
                  timing='Complete synchronized Oracle generation; reset, compilation, capture and warmup outside timing')
    solution.verification_padding = 64
    for load in cases:
        batch, length, count = load['batch_size'], load['prefix_tokens'], load['new_tokens']
        if batch == 1 or length != 32:
            continue
        row = dict(id=load['id'], batch=batch, length=length, count=count,
                   reference_outputs=load['reference_outputs'], samples=[], warmups=[])
        result['compute_loads'].append(row)
        for variant in ('aten', 'compiled-joined'):
            solution.verification_joined_compiled = variant == 'compiled-joined'
            if solution.verification_joined_compiled:
                # Reuse existing FP32 Inductor callable, but compile its NEW
                # [B,65,D] shape before capture, never a single-step plan.
                with torch.inference_mode(), solution._math():
                    solution._compiled_linear(torch.zeros((batch, 65, solution.width),
                        device=solution.device, dtype=torch.float32), solution._joined_weights[0])
                    torch.cuda.synchronize(solution.device)
            solution.prepare_fallback(batch, length + count)
            solution.prepare_verification_graphs(batch, length + count, all_buckets=False, widths=(65,))
            for warmup in (True, False):
                solution.reset()
                torch.cuda.synchronize(solution.device)
                started = time.perf_counter()
                outputs, metrics = oracle_generate(solution, load['prefixes'], count,
                                                   load['reference_outputs'], 64, torch)
                torch.cuda.synchronize(solution.device)
                elapsed = time.perf_counter() - started
                sample = dict(variant=variant, time_s=elapsed, outputs=outputs,
                              exact=outputs == load['reference_outputs'], metrics=metrics,
                              summary=summarize_oracle(metrics, count, 64))
                row['warmups' if warmup else 'samples'].append(sample)
                save()
                print('COMPUTE_K64', row['id'], variant, 'warmup=', warmup,
                      'full_s=', elapsed, 'exact=', sample['exact'], flush=True)
                if not sample['exact'] or not sample['summary']['perfect']:
                    raise ValueError('K64 joined compute exact/perfect gate failed; stop candidate')
        a, c = (sample['time_s'] for sample in row['samples'])
        row['reduction_percent'] = 100 * (1 - c / a)
        save()
