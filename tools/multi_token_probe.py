"""Fixed-work Eager/Graph probes for multi-token CPU/DCU bottlenecks."""
import json
import os
from pathlib import Path
import resource
import shutil
import statistics
import time


def check_probe(result):
    assert result['status'] == 'completed'
    assert result['precision']['parameters_fp32'] and not result['precision']['tf32']
    assert result['precision']['matmul'] == 'highest'
    assert len(result['probes']) == (2 if result.get('probe_wide') else 9)
    for probe in result['probes']:
        assert [row['mode'] for row in probe['samples']] == ['eager', 'graph', 'graph', 'eager']
        assert all(row['exact'] and row['wall_ms'] > 0 and row['stream_ms'] > 0 for row in probe['samples'])
        assert probe['capture_exact']
    if result['probe_trace_requested']:
        assert len(result['probe_traces']) == (2 if result.get('probe_wide') else 3)
        for trace in result['probe_traces']:
            assert trace['device_activity_count'] > 0
            assert {window['mode'] for window in trace['windows']} == {'eager', 'graph'}
            assert all(window['kernel_activity_count'] > 0 for window in trace['windows'])
    return dict(offline_check='PASS', scope='Fixed verification work. No generation performance claim.',
                comparisons=[dict(load=probe['load'], width=probe['width'], **probe['comparison'])
                             for probe in result['probes']])


def profile_pair(eager, graph, prefix, torch):
    """Reuse existing CSV and global timeline accounting, with no module ownership."""
    from profile_inference import write_events, write_device_events, count_launch_apis
    from timeline_report import DEVICE_CATEGORIES, interval, window_metrics

    labels = {'eager': 'multitoken.probe.eager', 'graph': 'multitoken.probe.graph'}
    print('PROBE_PROFILE_BEGIN ' + str(prefix), flush=True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as profiler:
        for mode, function in (('eager', eager), ('graph', graph)):
            torch.cuda.synchronize()
            with torch.profiler.record_function(labels[mode]):
                function()
                torch.cuda.synchronize()
        print('PROBE_PROFILE_STOP_AND_COLLECT', flush=True)
    print('PROBE_PROFILE_WRITE', flush=True)
    averages = profiler.key_averages()
    summary = write_events(Path(str(prefix) + '.csv'), averages)
    summary.update(count_launch_apis(averages))
    summary.update(write_device_events(Path(str(prefix) + '.device.csv'), profiler.events(), set(labels.values())))
    path = Path(str(prefix) + '.trace.json')
    profiler.export_chrome_trace(str(path))
    events = [row for row in json.loads(path.read_text())['traceEvents']
              if row.get('ph') == 'X' and 'ts' in row and 'dur' in row]
    devices = [row for row in events if row.get('cat') in DEVICE_CATEGORIES]
    device_ids = {row.get('args', {}).get('device') for row in devices}
    if len(device_ids) != 1 or None in device_ids:
        raise ValueError('Probe requires captured activities on one explicit device')
    windows = []
    for mode, label in labels.items():
        roots = [row for row in events if row.get('cat') == 'user_annotation' and row['name'] == label]
        if len(roots) != 1:
            raise ValueError('Missing or ambiguous explicit verification scope')
        windows.append(dict(mode=mode, **window_metrics(devices, interval(roots[0]))))
    summary.update(path=str(path), windows=windows,
                   window_basis='Explicit CPU scope including device synchronize, aligned trace clock. '
                                'Captured device interval unions, no module or operator ownership inferred.')
    return summary


def probe_screen(solution, cases, result, save, torch, output, trace_requested, wide=False):
    result.update(scope='Fixed-work Eager/Graph diagnosis, real prompts and FP32 model',
                  decision='INCONCLUSIVE', probes=[], probe_traces=[],
                  probe_trace_requested=trace_requested, probe_wide=wide,
                  limitations=['Stream event time can include idle gaps from host submission.',
                               'Prediction download wall time includes pending GPU work.',
                               'Trace busy unions describe captured activity, not hardware utilization.',
                               'No HBM traffic, bandwidth saturation, or hardware compute counters collected.'])
    result['cpu_environment'] = dict(
        affinity=sorted(os.sched_getaffinity(0)), logical_cpus=os.cpu_count(),
        torch_threads=torch.get_num_threads(), interop_threads=torch.get_num_interop_threads(),
        load_average=os.getloadavg(),
        environment={key: os.environ.get(key) for key in (
            'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'HIP_LAUNCH_BLOCKING', 'CUDA_LAUNCH_BLOCKING',
            'AMD_SERIALIZE_KERNEL', 'AMD_SERIALIZE_COPY')},
        external_tools={key: shutil.which(key) for key in ('hy-smi', 'rocprof', 'rocprofv3', 'rocprof-compute', 'perf')})
    selected = [load for load in cases if load['batch_size'] > 1]
    if wide:
        selected = [load for load in selected if load['prefix_tokens'] == 32]
        solution.verification_padding = 64
    with torch.cuda.device(solution.device), torch.inference_mode(), solution._math():
        for load in selected:
            batch, length = load['batch_size'], load['prefix_tokens']
            solution._allocate_rows(batch, length + load['new_tokens'])
            solution._rows_clean = False
            encoded = [solution.tokenizer.encode(prefix).ids for prefix in load['prefixes']]
            prefill = solution.model(input_ids=torch.tensor(encoded, dtype=torch.long, device=solution.device),
                                     use_cache=True, return_dict=True)
            for layer, (key, value) in enumerate(prefill.past_key_values):
                solution._row_keys[layer][:, :, :length].copy_(key)
                solution._row_values[layer][:, :, :length].copy_(value)
            logits = prefill.logits[:, -1].index_select(-1, solution.allowed_ids)
            first = solution.allowed_ids[logits.argmax(dim=-1)].cpu().tolist()
            del prefill
            widths = (1, 5, 9, 17) if length == 32 else (17,)
            if wide:
                widths = (65,)
            for width in widths:
                # Forced continuations are copied only from this request's
                # prompt. This is a cost probe, not candidate acceptance data.
                inputs = torch.tensor([[token] + (((row * ((width - 2) // len(row) + 1))[:width - 1]
                                                  if wide else row[-(width - 1):]) if width > 1 else [])
                                       for row, token in zip(encoded, first)],
                                      dtype=torch.long, device=solution.device)
                positions = torch.full((batch,), length, dtype=torch.long, device=solution.device)
                sizes = torch.full((batch,), width, dtype=torch.long, device=solution.device)

                def eager():
                    return solution._verify_rows(inputs, positions, sizes)

                # The verifier overwrites only its staged suffix. Repeating
                # exactly these inputs preserves all committed prefix KV.
                stream = torch.cuda.Stream(device=solution.device)
                stream.wait_stream(torch.cuda.current_stream(solution.device))
                with torch.cuda.stream(stream), solution._math():
                    for _ in range(3):
                        expected = eager()
                torch.cuda.current_stream(solution.device).wait_stream(stream)
                torch.cuda.synchronize(solution.device)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph), solution._math():
                    graph_output = eager()
                graph.replay()
                torch.cuda.synchronize(solution.device)
                row = dict(load=load['id'], batch=batch, width=width, matrix_rows=batch * width,
                           capacity=length + load['new_tokens'], capture_exact=torch.equal(expected, graph_output),
                           inputs=inputs.cpu().tolist(), positions=positions.cpu().tolist(), samples=[])
                weight_elements = sum(weight.numel() for weight in solution._joined_weights)
                weight_elements += sum(block.attn.out_proj.weight.numel() + block.mlp.fc_out.weight.numel()
                                       for block in solution.blocks)
                row['dense_projection_flops'] = 2 * batch * width * weight_elements
                row['projection_weight_bytes_one_logical_read'] = 4 * weight_elements
                row['projection_weight_only_flops_per_byte'] = batch * width / 2
                row['traffic_basis'] = 'Logical dense weights only. No measured HBM traffic or cache-hit assumption.'
                result['probes'].append(row)
                save()
                if not row['capture_exact']:
                    raise ValueError('Eager/Graph exact prediction gate failed')
                for mode in ('eager', 'graph', 'graph', 'eager'):
                    torch.cuda.synchronize(solution.device)
                    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    usage_before = resource.getrusage(resource.RUSAGE_THREAD)
                    wall, cpu = time.perf_counter(), time.thread_time()
                    start.record()
                    prediction = eager() if mode == 'eager' else graph.replay()
                    end.record()
                    enqueue_wall = time.perf_counter() - wall
                    enqueue_cpu = time.thread_time() - cpu
                    torch.cuda.synchronize(solution.device)
                    elapsed = time.perf_counter() - wall
                    thread_cpu = time.thread_time() - cpu
                    usage_after = resource.getrusage(resource.RUSAGE_THREAD)
                    prediction = prediction if mode == 'eager' else graph_output
                    sample = dict(mode=mode, wall_ms=elapsed * 1000,
                        enqueue_wall_ms=enqueue_wall * 1000, enqueue_thread_cpu_ms=enqueue_cpu * 1000,
                        sync_wall_ms=(elapsed - enqueue_wall) * 1000,
                        sync_thread_cpu_ms=(thread_cpu - enqueue_cpu) * 1000,
                        main_thread_cpu_ms=thread_cpu * 1000, stream_ms=start.elapsed_time(end),
                        voluntary_switches=usage_after.ru_nvcsw - usage_before.ru_nvcsw,
                        involuntary_switches=usage_after.ru_nivcsw - usage_before.ru_nivcsw,
                        exact=torch.equal(prediction, expected))
                    row['samples'].append(sample)
                    save()
                    if not sample['exact']:
                        raise ValueError('Probe replay changed argmax')
                means = {mode: statistics.mean(sample['wall_ms'] for sample in row['samples'] if sample['mode'] == mode)
                         for mode in ('eager', 'graph')}
                row['comparison'] = dict(eager_wall_ms=means['eager'], graph_wall_ms=means['graph'],
                                         eager_over_graph=means['eager'] / means['graph'])
                print(f'PROBE {load["id"]} M={batch * width} Eager={means["eager"]:.3f}ms '
                      f'Graph={means["graph"]:.3f}ms', flush=True)
                save()
                if trace_requested and width == (65 if wide else 17):
                    summary = profile_pair(eager, graph.replay, output / (load['id'] + '.verify%d' % width), torch)
                    summary['load'] = load['id']
                    result['probe_traces'].append(summary)
                    save()
                del graph, graph_output, expected, prediction
            solution.reset()
