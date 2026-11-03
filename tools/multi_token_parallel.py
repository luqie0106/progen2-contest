"""Fixed-work two-B4 Stream screen, independently of speculative acceptance."""
import statistics
import time


def check_parallel(result):
    assert result['status'] == 'completed'
    assert result['precision']['parameters_fp32'] and not result['precision']['tf32']
    assert result['precision']['matmul'] == 'highest'
    probe = result['parallel_probe']
    assert probe['group_rows'] == [list(range(4)), list(range(4, 8))]
    isolation = probe['isolation']
    assert all(isolation[key] for key in ('state_disjoint', 'native_plans_disjoint', 'native_handles_disjoint',
                                         'graph_pools_disjoint', 'streams_distinct',
                                         'source_modules_unchanged', 'readonly_weights_shared'))
    assert isolation['native_plan_count'] == 54
    handles = [set(row) for row in isolation['native_handle_ids']]
    assert len(handles) == 2 and all(len(row) == 1 for row in handles)
    assert handles[0].isdisjoint(handles[1])
    assert all(row.isdisjoint(isolation['original_native_handle_ids']) for row in handles)
    pointers = [set(row) for row in isolation['state_pointers']]
    assert len(pointers) == 2 and all(len(row) == 60 for row in pointers)
    assert pointers[0].isdisjoint(pointers[1])
    assert isolation['graph_pools'][0] != isolation['graph_pools'][1]
    assert isolation['stream_ids'][0] != isolation['stream_ids'][1]
    options = probe['compile_options']
    assert options['max_autotune_gemm_backends'] == 'TRITON'
    assert options['autotune_fallback_to_aten'] is False
    assert options['force_same_precision'] is True and options['triton.cudagraphs'] is False
    assert probe['baseline']['exact']
    expected = probe['baseline']['outputs']
    assert expected == probe['reference_outputs']
    assert [row['schedule'] for row in probe['warmups']] == ['serial', 'parallel']
    samples = probe['warmups'] + probe['quick_runs'] + probe['alternating']
    if 'batch8_full_decode' in probe:
        samples.append(probe['batch8_full_decode'])
    assert [row['schedule'] for row in probe['quick_runs']] == ['batch8', 'serial', 'parallel']
    for sample in samples:
        assert sample['exact'] and sample['wall_s'] > 0 and sample['device_span_ms'] > 0
        count = sample['count']
        assert count in (33, 256)
        assert sample['tokens_exact'] and sample['state_exact']
        assert sample['outputs'] == [row[:count] for row in expected]
        assert sample['replay_calls'] == (count - 1) * (1 if sample['schedule'] == 'batch8' else 2)
        assert len(sample['states']) == (1 if sample['schedule'] == 'batch8' else 2)
        for state in sample['states']:
            assert state == dict(counter=count, position=32 + count - 1,
                                 visible=32 + count - 1, kv_fp32=True)
    quick_serial, quick_parallel = probe['quick_runs'][1:]
    quick_gain = quick_parallel['wall_s'] <= .98 * quick_serial['wall_s']
    assert probe['quick_pass'] == quick_gain
    if quick_gain:
        assert [row['schedule'] for row in probe['alternating']] == ['serial', 'parallel', 'parallel', 'serial']
        assert all(row['count'] == 256 for row in probe['alternating'])
        passed = all(probe['alternating'][p]['wall_s'] <= .98 * probe['alternating'][s]['wall_s']
                     for s, p in ((0, 1), (3, 2)))
        assert probe['probe_decision'] == ('PROBE_GAIN' if passed else 'NO_GAIN')
    else:
        assert not probe['alternating'] and probe['probe_decision'] == 'NO_GAIN'
    assert result['decision'] == ('INCONCLUSIVE' if probe['probe_decision'] == 'PROBE_GAIN' else 'NO_GAIN')
    return dict(offline_check='PASS', decision=result['decision'],
                probe_decision=probe['probe_decision'], comparison=probe['comparison'],
                scope='Same-work decode-only concurrency. Full speculative generation remains unmeasured.')


def parallel_screen(solution, cases, result, save, torch, contest):
    from multi_token_verification.solution import Control
    from multi_token_verification.parallel import linear, private_group, restore, capture, state_pointers
    from tools.bench_joined_gemm_inductor import compile_options
    from mlp_native_decode_only.core import ROUTES

    load = next(row for row in cases if row['batch_size'] == 8)
    length, count = load['prefix_tokens'], load['new_tokens']
    assert (length, count) == (32, 256)
    result.update(scope='Load2 two private B4 integrated single-token Graphs on one gfx936',
                  timing='Probe wall/device span includes Graph submission and completion. '
                         'Prefill, seed restore, compilation, capture and output checking are outside probe timers.',
                  limitations=['Narrow decode-only fixed work. Speculative verification and CPU candidate work are absent.',
                               'Stream interval overlap includes idle time and does not prove concurrent kernels.',
                               'Private projections use FP32 Triton GEMMs. Compare against the original B8 route separately.',
                               'A positive probe requires a later complete-generation experiment.'])
    probe = dict(group_rows=[list(range(4)), list(range(4, 8))], quick_count=33,
                 warmups=[], quick_runs=[], alternating=[], probe_decision='INCONCLUSIVE',
                 reference_outputs=load['reference_outputs'])
    result['parallel_probe'] = probe
    save()
    device = solution.device
    with torch.cuda.device(device), torch.inference_mode(), solution._math():
        # Keep the official B8 full-generate boundary as a separate context
        # measurement. Expected outputs never enter the group execution path.
        warmup = Control.generate(solution, load['warmup_prefixes'], count)
        if len(warmup) != 8 or any(len(row) != count for row in warmup):
            raise ValueError('Invalid integrated warmup output')
        solution.reset()
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        baseline = Control.generate(solution, load['prefixes'], count)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        baseline = contest.validate_outputs(baseline, 8, count)
        probe['baseline'] = dict(time_s=elapsed, outputs=baseline, exact=baseline == load['reference_outputs'])
        save()
        if not probe['baseline']['exact']:
            raise ValueError('Original integrated B8 Token gate failed')

        encoded = [solution.tokenizer.encode(prefix).ids for prefix in load['prefixes']]
        if any(len(row) != length for row in encoded):
            raise ValueError('Unexpected encoded prompt length')
        prefill = solution.model(input_ids=torch.tensor(encoded, dtype=torch.long, device=device),
                                 use_cache=True, return_dict=True)
        logits = prefill.logits[:, -1].index_select(-1, solution.allowed_ids)
        seed = dict(kv=prefill.past_key_values, first=solution.allowed_ids[logits.argmax(dim=-1)])
        del prefill, logits
        torch.cuda.synchronize(device)

        options, _ = compile_options()
        options.update(max_autotune_gemm_backends='TRITON', autotune_fallback_to_aten=False,
                       force_same_precision=True)
        probe['compile_options'] = options
        probe['native_fc_out_route'] = ROUTES['fc_out'][4]
        compiled = torch.compile(linear, fullgraph=True, dynamic=False, options=options)
        original_modules = (solution.model.lm_head, tuple(block.attn.out_proj for block in solution.blocks))
        print('PARALLEL_PREPARE private B4 Graphs, Triton-only projections, native private fc_out', flush=True)

        def memory_state():
            free, total = torch.cuda.mem_get_info(device)
            return dict(free_bytes=free, total_bytes=total,
                        torch_allocated_bytes=torch.cuda.memory_allocated(device),
                        torch_reserved_bytes=torch.cuda.memory_reserved(device))

        probe['memory_before_empty_cache'] = memory_state()
        torch.cuda.empty_cache()
        probe['memory_after_empty_cache'] = memory_state()
        workers = []
        probe['group_allocation_memory'] = []
        for group in range(2):
            print('PARALLEL_GROUP_ALLOCATE group=%d memory=%s' % (group, memory_state()), flush=True)
            save()
            workers.append(private_group(solution, compiled))
            probe['group_allocation_memory'].append(memory_state())
            save()
        streams = [torch.cuda.Stream(device=device) for _ in workers]
        slices = [slice(0, 4), slice(4, 8)]
        pools = []
        probe['prepare_group_wall_s'] = []
        for index, (worker, stream, rows) in enumerate(zip(workers, streams, slices)):
            print('PARALLEL_GROUP_PREPARE group=%d' % index, flush=True)
            started = time.perf_counter()
            pools.append(capture(worker, stream, seed, rows, length, torch))
            probe['prepare_group_wall_s'].append(time.perf_counter() - started)
            save()
            print('PARALLEL_GROUP_CAPTURED group=%d' % index, flush=True)
        pointers = [set(state_pointers(worker)) for worker in workers]
        original_pointers = set(state_pointers(solution))
        plans = [plan for worker in workers for plan in worker._private_plans]
        native_handles = [[plan.handle_id for plan in worker._private_plans] for worker in workers]
        original_handles = {parts[role].__self__.handle_id for parts in solution._joined_parts
                            for role in ('fc_in', 'fc_out')}
        probe['isolation'] = dict(
            state_disjoint=pointers[0].isdisjoint(pointers[1])
                           and all(row.isdisjoint(original_pointers) for row in pointers),
            native_plans_disjoint=len({id(plan) for plan in plans}) == len(plans)
                and {id(plan) for plan in plans}.isdisjoint(
                    id(parts['fc_out'].__self__) for parts in solution._joined_parts),
            native_handles_disjoint=(len(set(native_handles[0])) == len(set(native_handles[1])) == 1
                and set(native_handles[0]).isdisjoint(native_handles[1])
                and all(set(row).isdisjoint(original_handles) for row in native_handles)),
            native_handle_ids=native_handles, original_native_handle_ids=sorted(original_handles),
            native_plan_count=len(plans), graph_pools_disjoint=pools[0] != pools[1],
            streams_distinct=streams[0].cuda_stream != streams[1].cuda_stream,
            source_modules_unchanged=(solution.model.lm_head is original_modules[0]
                and all(block.attn.out_proj is module for block, module in zip(solution.blocks, original_modules[1]))),
            readonly_weights_shared=all(worker._joined_weights is solution._joined_weights
                and worker.model.lm_head.weight is solution.model.lm_head.weight
                and all(block.attn.out_proj.weight is original.attn.out_proj.weight
                        for block, original in zip(worker.blocks, solution.blocks)) for worker in workers),
            state_pointers=[sorted(row) for row in pointers],
            graph_pools=[list(pool) for pool in pools], stream_ids=[stream.cuda_stream for stream in streams])
        save()
        if not all(probe['isolation'][key] for key in ('state_disjoint', 'native_plans_disjoint', 'native_handles_disjoint',
                   'graph_pools_disjoint', 'streams_distinct', 'source_modules_unchanged', 'readonly_weights_shared')):
            raise ValueError('Private group isolation gate failed')

        def sample(schedule, generated):
            chosen = [solution] if schedule == 'batch8' else workers
            assigned = [slice(0, 8)] if schedule == 'batch8' else slices
            selected_streams = streams[:1] if schedule == 'batch8' else streams
            for worker, rows in zip(chosen, assigned):
                restore(worker, seed, rows, length)
            torch.cuda.synchronize(device)
            coordinator = torch.cuda.current_stream(device)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            beginnings = [torch.cuda.Event(enable_timing=True) for _ in chosen]
            completions = [torch.cuda.Event(enable_timing=True) for _ in chosen]
            started = time.perf_counter()
            start.record(coordinator)
            for index, (worker, stream) in enumerate(zip(chosen, selected_streams)):
                stream.wait_event(start)
                if schedule == 'serial' and index:
                    stream.wait_event(completions[index - 1])
                with torch.cuda.stream(stream):
                    beginnings[index].record()
                    for _ in range(generated - 1):
                        worker._graph.replay()
                    completions[index].record()
            for complete in completions:
                coordinator.wait_event(complete)
            end.record(coordinator)
            end.synchronize()
            wall = time.perf_counter() - started
            outputs, states = [], []
            for worker in chosen:
                tokens = worker._tokens[:, :generated].cpu().tolist()
                outputs.extend(''.join(solution._output_chars[int(token)] for token in row) for row in tokens)
                states.append(dict(counter=int(worker._counter.item()), position=int(worker._position.item()),
                                   visible=int(worker._visible.sum().item()),
                                   kv_fp32=all(t.dtype == torch.float32 for t in (*worker._keys, *worker._values))))
            tokens_exact = outputs == [value[:generated] for value in baseline]
            state_exact = all(state == dict(counter=generated, position=length + generated - 1,
                                           visible=length + generated - 1, kv_fp32=True) for state in states)
            row = dict(schedule=schedule, count=generated, wall_s=wall, device_span_ms=start.elapsed_time(end),
                       replay_calls=len(chosen) * (generated - 1), outputs=outputs,
                       tokens_exact=tokens_exact, state_exact=state_exact, exact=tokens_exact and state_exact,
                       states=states,
                       stream_intervals_ms=[dict(start=start.elapsed_time(begin), end=start.elapsed_time(done))
                                            for begin, done in zip(beginnings, completions)])
            print('PARALLEL_SAMPLE schedule=%s count=%d wall_s=%.6f device_ms=%.3f exact=%s' %
                  (schedule, generated, wall, row['device_span_ms'], row['exact']), flush=True)
            return row

        for schedule in ('serial', 'parallel'):
            row = sample(schedule, probe['quick_count'])
            probe['warmups'].append(row)
            save()
            if not row['exact']:
                raise ValueError('Private group warmup Token gate failed')
        for schedule in ('batch8', 'serial', 'parallel'):
            row = sample(schedule, probe['quick_count'])
            probe['quick_runs'].append(row)
            save()
            if not row['exact']:
                raise ValueError('Private group quick Token gate failed')
        _, serial, parallel = probe['quick_runs']
        probe['quick_pass'] = parallel['wall_s'] <= .98 * serial['wall_s']
        probe['comparison'] = dict(quick_serial_s=serial['wall_s'], quick_parallel_s=parallel['wall_s'],
                                  quick_reduction_percent=100 * (1 - parallel['wall_s'] / serial['wall_s']),
                                  quick_original_b8_s=probe['quick_runs'][0]['wall_s'],
                                  quick_parallel_vs_b8_reduction_percent=100 * (1 - parallel['wall_s'] / probe['quick_runs'][0]['wall_s']))
        probe['probe_decision'] = 'NO_GAIN'
        if probe['quick_pass']:
            probe['batch8_full_decode'] = sample('batch8', count)
            if not probe['batch8_full_decode']['exact']:
                raise ValueError('Original B8 decode-only Token gate failed')
            save()
            for schedule in ('serial', 'parallel', 'parallel', 'serial'):
                row = sample(schedule, count)
                probe['alternating'].append(row)
                save()
                if not row['exact']:
                    raise ValueError('Private group full Token gate failed')
            samples = probe['alternating']
            serial_mean = statistics.mean(samples[index]['wall_s'] for index in (0, 3))
            parallel_mean = statistics.mean(samples[index]['wall_s'] for index in (1, 2))
            probe['comparison'].update(serial_mean_s=serial_mean, parallel_mean_s=parallel_mean,
                reduction_percent=100 * (1 - parallel_mean / serial_mean),
                original_b8_decode_s=probe['batch8_full_decode']['wall_s'],
                parallel_vs_b8_reduction_percent=100 * (1 - parallel_mean / probe['batch8_full_decode']['wall_s']))
            if all(samples[p]['wall_s'] <= .98 * samples[s]['wall_s'] for s, p in ((0, 1), (3, 2))):
                probe['probe_decision'] = 'PROBE_GAIN'
        result['decision'] = 'INCONCLUSIVE' if probe['probe_decision'] == 'PROBE_GAIN' else 'NO_GAIN'
        save()
