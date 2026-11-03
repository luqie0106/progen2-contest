#!/usr/bin/env python3
"""Gate 0 and conditional Gate 1, using the frozen integration execution paths."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from early_exit_draft.metrics import LAYERS, summarize, aggregate
from tools.run_storage import create_run_dir, set_run_permissions


def git(*args):
    return subprocess.check_output(['git', '-C', str(ROOT), *args], text=True).strip()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def timed(fn, repeat=3):
    import torch
    values = []
    output = None
    for _ in range(repeat):
        torch.cuda.synchronize()
        t = time.perf_counter()
        output = fn()
        torch.cuda.synchronize()
        values.append((time.perf_counter()-t)*1000)
    return output, dict(samples_ms=values, median_ms=statistics.median(values))


def choose(s, logits):
    return s.allowed_ids[logits.index_select(-1, s.allowed_ids).argmax(-1)]


def encode(s, prefixes):
    import torch
    return torch.tensor([s.tokenizer.encode(p).ids for p in prefixes], device=s.device)


def forward(s, ids, past=None):
    return s.model(input_ids=ids, past_key_values=past, use_cache=True,
                   output_attentions=False, output_hidden_states=False, return_dict=True)


def initialize(s, kv, pending, capacity):
    """Copy immutable committed KV; candidate tails are private and masked."""
    s._allocate(pending.shape[0], capacity)
    s._clear()
    length = kv[0][0].shape[2]
    for i in range(len(s.blocks)):
        s._keys[i][:,:,:length].copy_(kv[i][0])
        s._values[i][:,:,:length].copy_(kv[i][1])
    s._visible[:length].fill_(True)
    s._input.copy_(pending)
    s._position.fill_(length)
    s._counter.zero_()


@contextmanager
def truncated(s, n):
    """Reuse unchanged direct-step generator; compiled-tail loop ends at N."""
    import torch
    blocks, modules = s.blocks, s.model.transformer.h
    s.blocks = blocks[:n]
    s.model.transformer.h = torch.nn.ModuleList(list(modules)[:n])
    s._key = s._graph = None
    try:
        yield
    finally:
        s.blocks, s.model.transformer.h = blocks, modules
        s._key = s._graph = None


def gate0(s, load, run):
    import torch
    prefixes, count = load['prefixes'], load['new_tokens']
    # Compile/capture original full model before any observation wrapper exists.
    expected = s.generate(prefixes, count)
    if expected != load['reference_outputs']:
        raise RuntimeError('Current integration does not match public reference')
    truth = encode(s, expected)
    ids = encode(s, prefixes)
    captures = {}
    active = [False]
    def capture(n, h):
        if active[0] and n in LAYERS:
            captures[n] = h.detach().clone()
    handles = [b.register_forward_hook(lambda m, a, out, n=i+1: capture(n, out[0]))
               for i, b in enumerate(s.blocks)]
    # Decode bypasses block.forward. Its compiled tail returns raw residual h.
    original_tail = s._compiled_tail
    layer = [0]
    def tail(*args):
        result = original_tail(*args)
        layer[0] += 1
        capture(layer[0], result[0])
        return result
    handle_final = s.model.transformer.ln_f.register_forward_pre_hook(
        lambda m, args: capture(27, args[0]))
    s._compiled_tail = tail
    logits_saved, ranks = [], []
    try:
        active[0] = True
        result = forward(s, ids)
        active[0] = False
        s._allocate(len(prefixes), ids.shape[1]+count)
        initialize(s, result.past_key_values, truth[:, :1], ids.shape[1]+count)
        # First output is predicted by prefill; all later outputs use real direct decode.
        actual = result.logits[:, -1]
        for step in range(count):
            if step:
                captures.clear()
                layer[0] = 0
                active[0] = True
                s._step()
                active[0] = False
                if layer[0] != 26:
                    raise RuntimeError('Compiled-tail observation boundary changed')
                actual = s._last_logits
            if not torch.equal(choose(s, actual), truth[:, step]):
                raise RuntimeError(f'Observed eager trajectory differs from integration Graph at {step}')
            restricted = []
            for n in LAYERS:
                # Keep original shape for prefill's GEMM; then select last position.
                probe = s.model.lm_head(s.model.transformer.ln_f(captures[n]))[:, -1]
                restricted.append(probe.index_select(-1, s.allowed_ids))
            scores = torch.stack(restricted, 1)  # B,N,20
            if not torch.isfinite(scores).all():
                raise RuntimeError('Nonfinite logits')
            order = torch.argsort(scores, dim=-1, descending=True, stable=True)
            target = truth[:, step, None, None]
            ordered_ids = s.allowed_ids[order]
            rank = (ordered_ids == target).to(torch.int64).argmax(-1)
            if not torch.all(rank[:, -1] == 0):
                raise RuntimeError('Layer-27 observation fails reference argmax')
            ranks.append(rank.cpu())
            logits_saved.append(scores.cpu())
        rank_tensor = torch.stack(ranks, -1)
        raw = dict(allowed_ids=s.allowed_ids.cpu(), truth=truth.cpu(),
                   restricted_logits=torch.stack(logits_saved, 2), ranks=rank_tensor,
                   prefixes=prefixes, layers=LAYERS)
        torch.save(raw, run / (load['id']+'.pt'))
        rows = {str(n): [summarize(rank_tensor[row, j].tolist())
                        for row in range(len(prefixes))] for j, n in enumerate(LAYERS)}
        return dict(id=load['id'], rows=rows, aggregate={n:aggregate(r) for n,r in rows.items()},
                    historical_ngram_slowest_row_zero_based=1,
                    trajectory_check='all observed tokens equal unchanged integration Graph and public reference')
    finally:
        active[0] = False
        s._compiled_tail = original_tail
        handle_final.remove()
        for h in handles:
            h.remove()


def gate1(s, load, g0, candidates, run):
    import torch
    truth = encode(s, load['reference_outputs'])
    prompt = encode(s, load['prefixes'])
    count, batch = truth.shape[1], truth.shape[0]
    capacity = prompt.shape[1]+count
    # Same-session Graph single-token control, no observers or truncation installed.
    s.generate(load['prefixes'], count)
    control_full = timed(lambda:s.generate(load['prefixes'], count))[1]
    control_steps = []
    def control():
        return s._graph.replay()
    # Fixed committed context for single-step comparison, restored outside timing.
    starts = sorted(set((1, count//2, count-17)))
    costs = []
    for start in starts:
        context = torch.cat((prompt, truth[:,:start-1]), 1)
        full = forward(s, context)
        pending = truth[:,start-1:start]
        initialize(s, full.past_key_values, pending, capacity)
        if s._graph is None:
            s._capture()
        initialize(s, full.past_key_values, pending, capacity)
        single_samples = []
        for _ in range(3):
            initialize(s, full.past_key_values, pending, capacity)
            single_samples.append(timed(control, 1)[1]['median_ms'])
        control_steps.append(dict(samples_ms=single_samples, median_ms=statistics.median(single_samples)))
        for n in candidates:
            with truncated(s, n):
                # Validate shared-prefix KV exactly before allowing slice-copy reuse.
                fresh, prefill_time = timed(lambda:forward(s, context))
                for i, (k,v) in enumerate(fresh.past_key_values):
                    if not torch.equal(k, full.past_key_values[i][0]) or not torch.equal(v, full.past_key_values[i][1]):
                        raise RuntimeError('Truncated/full prefix KV differs; reuse disallowed')
                s._allocate(batch, capacity)
                s._capture()
                for k in (1,4,8,16):
                    modes = {}
                    candidates_by_mode = {}
                    for mode in ('eager','graph'):
                        durations, init_times, tokens = [], [], None
                        for rep in range(4):  # One untimed warmup plus three samples.
                            _, it = timed(lambda:initialize(s, full.past_key_values, pending, capacity), 1)
                            fn = s._step if mode=='eager' else s._graph.replay
                            def draft():
                                for _ in range(k):
                                    fn()
                            _, dt = timed(draft, 1)
                            current = s._tokens[:,:k].clone()
                            if tokens is not None and not torch.equal(tokens,current):
                                raise RuntimeError('Draft repeat tokens differ')
                            tokens = current
                            if rep:
                                durations.append(dt['median_ms']); init_times.append(it['median_ms'])
                        modes[mode] = dict(samples_ms=durations, median_ms=statistics.median(durations),
                                           state_copy_ms=statistics.median(init_times))
                        candidates_by_mode[mode] = tokens
                    if not torch.equal(candidates_by_mode['eager'], candidates_by_mode['graph']):
                        raise RuntimeError('Draft Eager/Graph mismatch')
                    cand = candidates_by_mode['graph']
                    hits = cand == truth[:,start:start+k]
                    accepted = hits.to(torch.int64).cumprod(-1).sum(-1).cpu().tolist()
                    costs.append(dict(layer=n,k=k,start=start,modes=modes,
                                      prefill=prefill_time,accepted=accepted,
                                      candidates=cand.cpu().tolist()))
                    save(run/(load['id']+'-gate1.json'),costs)
        # Full model is restored before verification. Verify draft contexts, not true futures.
        for row in [r for r in costs if r['start']==start]:
            cand = torch.tensor(row['candidates'],device=s.device)
            verify_ids = torch.cat((pending,cand),1)
            def verify():
                return forward(s,verify_ids,full.past_key_values).logits
            eager, eager_time = timed(verify)
            graph = torch.cuda.CUDAGraph()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                verify(); verify()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            with torch.cuda.graph(graph):
                captured = verify()
            _, graph_time = timed(graph.replay)
            if not torch.equal(choose(s,eager),choose(s,captured)):
                raise RuntimeError('Verification Eager/Graph argmax mismatch')
            actual_accept = (choose(s,captured)[:,:row['k']] == cand).long().cumprod(-1).sum(-1).cpu().tolist()
            if actual_accept != row['accepted']:
                raise RuntimeError('Candidate-prefix verification disagrees with true greedy trajectory')
            row['verify'] = dict(eager=eager_time, graph=graph_time,
                                 path='installed model.forward fixed committed KV; not multi-token branch')
            advances = [min(a+1,count-start) for a in actual_accept]
            # Lockstep batch: advance only the common accepted prefix.
            advance = min(advances)
            row['advance_per_row'] = advances
            row['lockstep_advance'] = advance
            row['effective_ms_per_token'] = (row['modes']['graph']['median_ms']+
                graph_time['median_ms']+row['modes']['graph']['state_copy_ms'])/advance
            row['excluded_state_costs'] = 'host acceptance download/decision, full-KV commit, rollback; estimate optimistic'
            save(run/(load['id']+'-gate1.json'),costs)
        save(run/(load['id']+'-gate1.json'),costs)
    return dict(id=load['id'], control_full=control_full, control_steps=control_steps, windows=costs)


def report(result):
    lines = ['# ProGen2 early-exit screen', '', 'Decision: '+result['decision'], '',
             'Execution SHA: '+result['commit'], '',
             'Gate 0 uses actual integration eager direct decode on the exact Graph greedy trajectory.',
             'Runs are positive maximal runs; zero-hit ratio is the fraction of positions that miss.',
             'Simulations are oracle-context approximations, not actual draft acceptance.', '']
    for load in result['gate0']:
        lines += ['## '+load['id'], '', '|Scope|Layer|Top1|Top2|Top4|Mean run|K16 batch advance|',
                  '|---|---:|---:|---:|---:|---:|---:|']
        for n in map(str,LAYERS):
            a=load['aggregate'][n]
            for scope,r,advance in [('all',a,a['simulation']['16']['batch_advance']),
                                    ('slow row 1',load['rows'][n][1],load['rows'][n][1]['simulation']['16']['advance_per_round'])]:
                lines.append(f"|{scope}|{n}|{r['top1']:.4f}|{r['top2']:.4f}|{r['top4']:.4f}|{r['mean_run']:.3f}|{advance:.3f}|")
    lines += ['', '## Gate 1', '', '|Load|N|Start|K|Draft ms|State copy ms|Verify Graph ms|Lockstep advance|Optimistic ms/token|',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for load in result['gate1']:
        for w in load['windows']:
            lines.append(f"|{load['id']}|{w['layer']}|{w['start']}|{w['k']}|{w['modes']['graph']['median_ms']:.3f}|{w['modes']['graph']['state_copy_ms']:.3f}|{w['verify']['graph']['median_ms']:.3f}|{w['lockstep_advance']}|{w['effective_ms_per_token']:.3f}|")
    lines += ['', result.get('reason',''), '', 'Missing hardware or any failed correctness check prevents PROMISING.']
    return '\n'.join(lines)+'\n'


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-root',required=True)
    p.add_argument('--assets',default=str(ROOT/'progen2'))
    p.add_argument('--gate0-only',action='store_true')
    args=p.parse_args()
    run=create_run_dir(Path(args.output_root),ROOT)
    print('RUN_DIR='+str(run),flush=True)
    result=dict(decision='INCONCLUSIVE',commit=git('rev-parse','HEAD'),
                base='73327dfe67d3c91c9ffd24e12ad9115e7f3b9ed2',
                git_status=git('status','--short'),gate0=[],gate1=[])
    try:
        import public_test as contest
        # Wrapper relocates contest's runtime cache under this personal run.
        original_root = contest.ROOT
        contest.ROOT = run
        contest.configure_runtime()
        contest.ROOT = original_root
        import torch
        torch.set_num_threads(1)
        torch.set_float32_matmul_precision('highest')
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        if not torch.cuda.is_available() or torch.version.hip is None:
            raise RuntimeError('Requires real HIP gfx936; no local substitute')
        props=torch.cuda.get_device_properties(0)
        if not str(getattr(props,'gcnArchName','')).startswith('gfx936'):
            raise RuntimeError('Expected gfx936')
        import inspect
        result['model_source_note']='Loaded source saved once; model weights unchanged.'
        result['environment']=dict(torch=torch.__version__,hip=torch.version.hip,
                                   device=str(props),tf32=False,precision='highest')
        assets=Path(args.assets)
        s=contest.load_solution(ROOT/'submission',assets/'checkpoints/progen2-medium',assets/'tokenizer.json','cuda:0')
        source = inspect.getsource(sys.modules[type(s.model).__module__])
        (run/'loaded_model_source.py').write_text(source,encoding='utf-8')
        if len(s.blocks)!=27 or any(p.dtype!=torch.float32 for p in s.model.parameters()):
            raise RuntimeError('Expected unmodified FP32 27-layer model')
        loads=[l for l in json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
               if l['batch_size']==8 or (l['batch_size']==4 and l['new_tokens']==512)]
        with torch.inference_mode(), s._math():
            for load in loads:
                print('GATE0 '+load['id'],flush=True)
                result['gate0'].append(gate0(s,load,run))
                save(run/'result.json',result)
            # Frozen screening heuristic: useful low/mid depth must work on BOTH hard rows.
            # No theory claim: 50% top1 + >=2 oracle-context batch advancement at K16.
            candidates=[n for n in (9,12,15,18,21) if all(
                g['rows'][str(n)][1]['top1']>=.5 and
                g['aggregate'][str(n)]['simulation']['16']['batch_advance']>=2
                for g in result['gate0'])][:3]
            result['selected_layers']=candidates
            if not candidates:
                result.update(decision='NO_GAIN',reason='Gate 0 frozen quick-screen heuristic failed; stop, no full speculative implementation.')
            elif args.gate0_only:
                result['reason']='Gate 1 deliberately not run; hardware cost evidence missing.'
            else:
                for load,g0 in zip(loads,result['gate0']):
                    print('GATE1 '+load['id'],flush=True)
                    result['gate1'].append(gate1(s,load,g0,candidates,run))
                    save(run/'result.json',result)
                # Only reject when every sampled layer/K fails even optimistic measured costs.
                failures=[]
                for load in result['gate1']:
                    baseline=statistics.median(t['median_ms'] for t in load['control_steps'])
                    failures.append(all(w['effective_ms_per_token']>=baseline for w in load['windows']))
                if all(failures):
                    result.update(decision='NO_GAIN',reason='All sampled configurations lose even with optimistic state accounting. Stop.')
                else:
                    result['reason']='Potential sampled gain; full KV commit/host synchronization costs and broader acceptance windows remain unmeasured. INCONCLUSIVE; no complete decoder developed.'
    except BaseException:
        result['decision']='INCONCLUSIVE'
        result['error']=traceback.format_exc()
        raise
    finally:
        save(run/'result.json',result)
        (run/'REPORT.md').write_text(report(result),encoding='utf-8')
        set_run_permissions(run)
        print('DECISION='+result['decision'],flush=True)

if __name__=='__main__':
    main()
