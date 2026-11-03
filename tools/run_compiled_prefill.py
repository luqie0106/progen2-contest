import json, sys, statistics
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import public_test as contest
from compiled_prefill.solution import Solution
contest.configure_runtime()
if not torch.cuda.is_available() or torch.version.hip is None:
    raise RuntimeError('ENVIRONMENT_BLOCKED: requires BW ROCm device')
root=Path(__file__).resolve().parents[1]
s=Solution(str(root/'progen2/checkpoints/progen2-medium'), str(root/'progen2/tokenizer.json'), 'cuda:0')
loads=json.loads((root/'public_test_data/public_cases.json').read_text())['loads']
report={'thresholds':{'prefill_gain':0.05,'host_gain':0.02},'loads':[]}
def run(load):
    s.timing=False
    s.generate(load['prefixes'],load['new_tokens'])
    s.capture_before=s._capture_count;s.timing=True
    rows=[]
    for _ in range(5):
        tokens=s.generate(load['prefixes'],load['new_tokens']);rows.append(s.last_timing)
    return tokens,{k:statistics.median(r[k] for r in rows) for k in rows[0]}
# Baseline split before compilation; same inputs checked across repeated requests.
base={}
for load in (loads[0],loads[3]):
    tokens, timing = run(load)
    base[load['id']] = (tokens, timing)
    report['loads'].append(dict(id=load['id'], baseline=timing,
                                prefill_fraction=timing['prefill_ms']/timing['device_span_ms']))
    Path('compiled_prefill_baseline.json').write_text(json.dumps(report, indent=2))
    print('BASELINE', load['id'], json.dumps(timing), flush=True)
if '--baseline-only' in sys.argv:
    sys.exit(0)
s.enable_compile()
# Validate every MLP locally, on real layer inputs, before full generation.
handles=[]
def validate(module,args):
    x=args[0]
    if tuple(x.shape[:2]) != (4,512):return
    i=next(i for i,b in enumerate(s.blocks) if b.mlp is module)
    torch.testing.assert_close(s.compiled[i](x),s.originals[i](x),rtol=1e-5,atol=1e-5)
for b in s.blocks:handles.append(b.mlp.register_forward_pre_hook(validate))
s.timing=False;s.generate(loads[3]['prefixes'],loads[3]['new_tokens'])
for h in handles:h.remove()
from torch._dynamo.utils import counters
before=dict(counters['stats'])
for load in (loads[0],loads[3]):
    tokens,timing=run(load);ref,old=base[load['id']]
    if tokens!=ref:raise RuntimeError('NUMERICAL_FAILURE: full tokens differ')
    row = next(row for row in report['loads'] if row['id'] == load['id'])
    row.update(compiled=timing, token_equal=True)
report['timing_compile_stats_before']=before
report['timing_compile_stats_after']=dict(counters['stats'])
r=report['loads'][1];a=r['baseline'];b=r['compiled']
if report['timing_compile_stats_before'] != report['timing_compile_stats_after']:
    report['status'] = 'ENVIRONMENT_BLOCKED'
    report['reason'] = 'Dynamo stats changed after warmup; timings require investigation'
else:
    report['status']='POSITIVE_CANDIDATE' if b['host_ms']<a['host_ms']*.98 and b['prefill_ms']<a['prefill_ms']*.95 else 'NO_GAIN'
Path('compiled_prefill_result.json').write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
