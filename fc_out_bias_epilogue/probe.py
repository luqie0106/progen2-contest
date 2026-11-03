"""Rotate 27 native fc_out plans and real post-GELU inputs; one candidate."""
import hashlib
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'tools'), str(ROOT/'progen2')]
from mlp_native_common import write
from fc_out_bias_epilogue.graph_nodes import CaptureNodes
BATCHES = (1, 4, 8)


def device_nodes(row):
    return sum(row['node_types'].count(kind) for kind in (0,1,2))


def decide(rows):
    if [r['batch'] for r in rows] != list(BATCHES):
        return dict(status='INCONCLUSIVE', eligible_batches=[])
    if any(not r['numerical_pass'] or not r['graph_pass'] or not r['stable'] for r in rows):
        return dict(status='INCONCLUSIVE', eligible_batches=[])
    batches = [r['batch'] for r in rows if r['median_us']['B'] < r['median_us']['A']]
    return dict(status='LOCAL_PASS' if batches else 'NO_GAIN', eligible_batches=batches)


def main(out):
    import public_test as contest
    from fc_out_bias_epilogue.runtime import install_run_cache
    install_run_cache()
    contest.configure_runtime()
    import torch
    from long_kv_attention.solution import Solution as Current
    from fc_out_bias_epilogue.solution import make_projection
    from mlp_native_environment import environment, require_runtime
    from mlp_native_common import compare, sha
    from mlp_native.runtime import load_native
    torch.set_float32_matmul_precision('highest')
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    before = environment(torch)
    require_runtime(torch, before)
    if not str(before['arch']).startswith('gfx936'):
        raise RuntimeError('This experiment requires actual gfx936')
    write(out/'environment-before.json',before)
    audit = CaptureNodes()
    class Capture(Current):
        decode_mode = 'eager'
    model = Capture(ROOT/'progen2/checkpoints/progen2-medium',ROOT/'progen2/tokenizer.json')
    compiled = make_projection()
    native = load_native()
    write(out/'runtime.json',dict(native_sha256=sha(native.__file__),native_path=native.__file__,
          hip_library=audit.library,metadata=model.metadata,
          assets={str(p.relative_to(model.model_dir)):sha(p) for p in sorted(model.model_dir.glob('*'))
                  if p.is_file() and p.suffix in ('.json','.bin','.safetensors')},
          tokenizer_sha256=sha(model.tokenizer_path),
          weight_shapes=[list(b.mlp.fc_out.weight.shape) for b in model.blocks],
          rotated_weight_bytes=sum(b.mlp.fc_out.weight.numel()*4 for b in model.blocks)))
    originals = [parts['fc_out'] for parts in model._joined_parts]
    def observed(layer):
        def call(x):
            if len(model.samples[layer]) < 3:
                model.samples[layer].append(x.clone())
            return originals[layer](x)
        return call
    for layer,parts in enumerate(model._joined_parts):
        parts['fc_out'] = observed(layer)
    cases = json.loads((out/'cases.json').read_text())['loads']
    result = dict(status='RUNNING',rows=[],layers=27,decode_steps=3,samples_per_arm=20,
                  full_candidate_tokens='NOT_RUN',end_to_end='NOT_RUN',profiler=False)
    write(out/'local.json',result)
    with torch.inference_mode():
        # Existing compiler autotuning is setup work. One fixed epilogue path.
        for batch in BATCHES:
            x = torch.zeros((batch,1,6144),device=model.device,dtype=torch.float32)
            block = model.blocks[0].mlp.fc_out
            compiled(x,block.weight,block.bias)
        torch.cuda.synchronize()
        for batch in BATCHES:
            case = next(c for c in cases if c['batch_size']==batch)
            model.samples = [[] for _ in model.blocks]
            outputs = model.generate(case['prefixes'],4)
            if outputs != [v[:4] for v in case['reference_outputs']]:
                raise RuntimeError('Control short Token check failed')
            if any(len(s)!=3 for s in model.samples):
                raise RuntimeError('Missing real post-GELU inputs for 27 layers')
            inputs = [(layer,model.samples[layer][step]) for step in range(3) for layer in range(27)]
            torch.save([[x.cpu() for x in samples] for samples in model.samples],out/f'b{batch}-inputs.pt')
            def region(name):
                values = []
                for layer,x in inputs:
                    block = model.blocks[layer].mlp.fc_out
                    values.append(originals[layer](x) if name=='A' else compiled(x,block.weight,block.bias))
                return values
            graphs,values,nodes={}, {}, {}
            for name in ('A','B'):
                stream=torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        region(name)
                torch.cuda.current_stream().wait_stream(stream)
                torch.cuda.synchronize()
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    values[name]=region(name)
                    nodes[name]=audit.snapshot(torch.cuda.current_stream())
                graph.replay()
                torch.cuda.synchronize()
                graphs[name]=graph
            first=[t.clone() for t in values['B']]
            numerical=[dict(layer=i%27,step=i//27,**compare(torch,a,b))
                       for i,(a,b) in enumerate(zip(values['A'],first))]
            graphs['B'].replay()
            torch.cuda.synchronize()
            stable=all(torch.equal(a,b) for a,b in zip(first,values['B']))
            samples=dict(A=[],B=[])
            for _ in range(10):
                for name in ('A','B','B','A'):
                    begin,end=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
                    begin.record()
                    graphs[name].replay()
                    end.record()
                    end.synchronize()
                    samples[name].append(begin.elapsed_time(end)*1000)
            graph_pass=(nodes['B']['kernels']==81 and nodes['B']['memcpy']==0
                        and nodes['B']['node_types'].count(2)==0
                        and all(n['child_graphs']==0 for n in nodes.values())
                        and device_nodes(nodes['A'])>device_nodes(nodes['B'])
                        and all(t.dtype==torch.float32 and t.is_contiguous() for t in values['B']))
            torch.save(dict(A=[t.cpu() for t in values['A']],B=[t.cpu() for t in first],
                            B_after_replays=[t.cpu() for t in values['B']]),out/f'b{batch}-outputs.pt')
            medians={n:statistics.median(xs) for n,xs in samples.items()}
            row=dict(batch=batch,samples_us=samples,median_us=medians,
                     reduction_pct=100*(1-medians['B']/medians['A']),numerical=numerical,
                     numerical_pass=all(r['passed'] for r in numerical),graph=nodes,graph_pass=graph_pass,stable=stable)
            result['rows'].append(row)
            write(out/'local.json', result)
            print('LOCAL',batch,medians,'REDUCTION_PCT',row['reduction_pct'],
                  'NUMERICAL',row['numerical_pass'],'GRAPH',graph_pass,flush=True)
            for graph in graphs.values():
                graph.reset()
            del graphs,values,first
    result.update(decide(result['rows']))
    write(out/'local.json',result)
    write(out/'environment-after.json',environment(torch))
    print('LOCAL_DECISION',result['status'],'ELIGIBLE_BATCHES',result['eligible_batches'],flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
