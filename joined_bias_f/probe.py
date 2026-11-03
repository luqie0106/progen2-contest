"""Same-session B1/B4/B8 screen of F, rotating all 27 real layer weights."""
import hashlib
import json
import inspect
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools'), str(ROOT/'progen2')]
from joined_bias_f.graph_nodes import CaptureNodes
from mlp_native_common import write


def local_decision(rows):
    if len(rows) != 3 or any(not row['exact'] or not row['graph_pass'] for row in rows):
        return 'INCONCLUSIVE'
    return 'LOCAL_PASS' if all(row['median_us']['F'] < row['median_us']['A'] for row in rows) else 'NO_GAIN'


def main(out):
    import public_test as contest
    from joined_bias_f.runtime import install_run_cache
    install_run_cache()
    contest.configure_runtime()
    import torch
    import triton
    from long_kv_attention.solution import Solution as Current
    from persistent_decode.kernel import project
    from mlp_native_environment import environment, require_runtime
    from mlp_native.runtime import load_native
    from mlp_native_common import sha

    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    before = environment(torch)
    require_runtime(torch, before)
    if not str(before['arch']).startswith('gfx936'):
        raise RuntimeError('This screen requires real gfx936 hardware')
    write(out/'environment-before.json', before)

    class Capture(Current):
        decode_mode = 'eager'

        def _joined_projection(self, layer, x):
            # Three actual consecutive decode steps, preserving each layer's input.
            if len(self.samples[layer]) < 3:
                self.samples[layer].append(x.clone())
            return super()._joined_projection(layer, x)

    model = Capture(ROOT/'progen2/checkpoints/progen2-medium', ROOT/'progen2/tokenizer.json')
    audit = CaptureNodes()
    native = load_native()
    library = Path(native.library())
    write(out/'runtime.json', dict(native_path=str(library),
          native_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
          hip_library=audit.library, triton=triton.__version__, metadata=model.metadata,
          assets={str(p.relative_to(model.model_dir)): sha(p) for p in sorted(model.model_dir.glob('*'))
                  if p.is_file() and p.suffix in ('.json', '.bin', '.safetensors')},
          tokenizer_sha256=sha(model.tokenizer_path),
          model_source_sha256=sha(inspect.getsourcefile(type(model.model.transformer))),
          weight_shapes=[list(w.shape) for w in model._joined_weights],
          joined_weight_bytes=sum(w.numel()*w.element_size() for w in model._joined_weights)))
    result = dict(status='RUNNING', rows=[], full_tokens='NOT_RUN', end_to_end='NOT_RUN',
                  policy='All B1/B4/B8: exact FP32 outputs, graph nodes 162 to 81, F median < A median; then full Token and generation gates',
                  samples_per_arm=20, layers=27, decode_steps=3, profiler=False)
    write(out/'local.json', result)
    cases = json.loads((out/'cases.json').read_text())['loads']
    with torch.inference_mode():
        for batch in (1, 4, 8):
            case = next(c for c in cases if c['batch_size'] == batch)
            model.samples = [[] for _ in model.blocks]
            outputs = model.generate(case['prefixes'], 4)
            if outputs != [value[:4] for value in case['reference_outputs']]:
                raise RuntimeError('Control four-token check failed')
            if any(len(samples) != 3 for samples in model.samples):
                raise RuntimeError('Expected three real inputs for every layer')
            # A complete layer sweep precedes the next decode step. No layer-0 loop.
            inputs = [(layer, model.samples[layer][step]) for step in range(3) for layer in range(27)]
            torch.save([[x.cpu() for x in samples] for samples in model.samples], out/f'b{batch}-inputs.pt')

            def region(name):
                values = []
                for layer, x in inputs:
                    if name == 'A':
                        value = Current._joined_projection(model, layer, x)
                    else:
                        value = project(x, model._joined_weights[layer], model._joined_biases[layer],
                                        persistent=False)[0]
                    values.append(value)
                return values

            graphs, values, nodes, layouts = {}, {}, {}, {}
            for name in ('A', 'F'):
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        region(name)
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    values[name] = region(name)
                    nodes[name] = audit.snapshot(torch.cuda.current_stream())
                graph.replay()
                torch.cuda.synchronize()
                graphs[name] = graph
                # Exercise the exact downstream QKV split/view/transpose contract.
                layouts[name] = []
                for qkv, mlp in values[name]:
                    q, v, k = qkv.split(model.width, dim=-1)
                    shaped = [t.view(batch, 1, model.heads, model.head_width).transpose(1, 2)
                              for t in (q, v, k)]
                    layouts[name].append(dict(qkv_stride=list(qkv.stride()), mlp_stride=list(mlp.stride()),
                                              qkv_views_share_storage=all(t.untyped_storage().data_ptr() ==
                                                  qkv.untyped_storage().data_ptr() for t in shaped),
                                              mlp_contiguous=mlp.is_contiguous()))
            _, compiled = project(inputs[0][1], model._joined_weights[0], model._joined_biases[0],
                                  persistent=False)
            binary = compiled.asm['hsaco']
            (out/f'b{batch}-F.hsaco').write_bytes(binary)
            resources = dict(registers=getattr(compiled, 'n_regs', None),
                             spills=getattr(compiled, 'n_spills', None),
                             hsaco_sha256=hashlib.sha256(binary).hexdigest())
            differences = [dict(layer=index % 27, step=index // 27,
                                exact=all(torch.equal(a, f) for a, f in zip(a_pair, f_pair)),
                                max_abs=max(float((a-f).abs().max()) for a, f in zip(a_pair, f_pair)))
                           for index, (a_pair, f_pair) in enumerate(zip(values['A'], values['F']))]
            torch.save({name: [(q.cpu(), m.cpu()) for q, m in pairs]
                        for name, pairs in values.items()}, out/f'b{batch}-outputs.pt')
            samples = {name: [] for name in graphs}
            # Fixed mirrored order, retaining all 20 samples of 81 projections.
            for _ in range(10):
                for name in ('A', 'F', 'F', 'A'):
                    start = torch.cuda.Event(enable_timing=True)
                    end = torch.cuda.Event(enable_timing=True)
                    start.record()
                    graphs[name].replay()
                    end.record()
                    end.synchronize()
                    samples[name].append(start.elapsed_time(end)*1000)
            graph_pass = (nodes['A']['kernels'] == 162 and nodes['F']['kernels'] == 81
                          and all(node['memcpy'] == 0 and node['child_graphs'] == 0 for node in nodes.values())
                          and all(item['qkv_views_share_storage'] and item['mlp_contiguous']
                                  for arm in layouts.values() for item in arm))
            medians = {name: statistics.median(times) for name, times in samples.items()}
            row = dict(batch=batch, samples_us=samples, median_us=medians,
                       reduction_pct=100*(1-medians['F']/medians['A']),
                       numerical=differences, exact=all(item['exact'] for item in differences),
                       graph=nodes, layouts=layouts, graph_pass=graph_pass, resources=resources)
            result['rows'].append(row)
            write(out/'local.json', result)
            print('BATCH', batch, 'MEDIAN_REGION_US', medians,
                  'REDUCTION_PCT', row['reduction_pct'], 'EXACT', row['exact'],
                  'GRAPH_PASS', graph_pass, flush=True)
            for graph in graphs.values():
                graph.reset()
            del values, graphs
    result['status'] = local_decision(result['rows'])
    write(out/'local.json', result)
    write(out/'environment-after.json', environment(torch))
    print('LOCAL_DECISION', result['status'], flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]))
