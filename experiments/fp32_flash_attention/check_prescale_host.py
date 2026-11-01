#!/usr/bin/env python3
"""CPU-only structural checks; never imports Torch/Triton or simulates device math."""
import ast
import hashlib
import importlib.util
from pathlib import Path
import struct
import math

ROOT=Path(__file__).resolve().parent

def module(name):
    spec=importlib.util.spec_from_file_location(name,ROOT/(name+'.py'))
    obj=importlib.util.module_from_spec(spec); spec.loader.exec_module(obj)
    return obj

def funcs(name):
    return {n.name:n for n in ast.parse((ROOT/(name+'.py')).read_text()).body if isinstance(n,ast.FunctionDef)}

def dump(n): return ast.dump(n,include_attributes=False)

def main():
    candidate=(ROOT/'fp32_prescale.py').read_text()
    # Undo precisely this single arithmetic hypothesis; everything else must be original.
    restored=candidate.replace('import math\nimport struct\n','').replace('A: tl.constexpr','SCALE: tl.constexpr')
    restored=restored.replace('    q = q.to(tl.float32) * tl.full((), A, tl.float32)\n','')
    restored=restored.replace('        k = k.to(tl.float32) * tl.full((), A, tl.float32)\n','')
    restored=restored.replace("scores = tl.dot(q, k, input_precision='ieee', out_dtype=tl.float32)","scores = tl.dot(q, k, input_precision='ieee', out_dtype=tl.float32) * SCALE")
    restored=restored.replace('scores = tl.sum(k * q[None, :], axis=1)','scores = tl.sum(k * q[None, :], axis=1) * SCALE')
    restored=restored.replace('    a = struct.unpack("<f", struct.pack("<f", math.sqrt(scale)))[0]\n','')
    restored=restored.replace('k.shape[-2], a, 32','k.shape[-2], scale, 32').replace('h, length, a, bool','h, length, scale, bool')
    orig=ast.parse((ROOT/'fp32_forward.py').read_text()); back=ast.parse(restored)
    orig.body=orig.body[1:];back.body=back.body[1:]
    assert dump(orig)==dump(back),'Unexpected candidate difference'
    original=funcs('run_correctness'); new=funcs('run_prescale')
    for name in ('cases','make_inputs','describe','capture_log'):
        assert dump(original[name])==dump(new[name]),name
    # No tolerance/seed/reference/check-order changes in the frozen loop.
    execute=new['execute']
    execute.body=[n for n in execute.body if not (isinstance(n,ast.ImportFrom) and n.module=='resource_preflight')]
    for n in ast.walk(execute):
        if isinstance(n,ast.ImportFrom) and n.module=='fp32_prescale': n.module='fp32_forward'
        if isinstance(n,ast.Call) and isinstance(n.func,ast.Name) and n.func.id=='preflight_resources':
            n.func=ast.Attribute(value=ast.Name(id='probe_layout',ctx=ast.Load()),attr='preflight',ctx=ast.Load())
    execute.body=[n for n in execute.body if not (isinstance(n,ast.Expr) and isinstance(n.value,ast.Call) and isinstance(n.value.func,ast.Name) and n.value.func.id=='replay_saved') and not (isinstance(n,ast.If) and "replay_passed" in dump(n.test))]
    # Config adds provenance only, not numeric options.
    config=next(n for n in execute.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='config' for t in n.targets))
    config.value.keywords=[kw for kw in config.value.keywords if kw.arg not in ('candidate','a_fp32','a_bits')]
    execute.body[-1].value.keywords=[kw for kw in execute.body[-1].value.keywords if kw.arg!='status']
    assert dump(original['execute'])==dump(execute),'Frozen execution loop drift'
    old_metric=original['metric_record']; metric=new['metric_record']
    metric.body[-1].value.keywords=[kw for kw in metric.body[-1].value.keywords if kw.arg!='violation_count']
    assert dump(old_metric)==dump(metric),'Metric/threshold drift'
    runner=module('run_prescale'); frozen=module('run_correctness')
    assert len(frozen.cases())==37 and len(frozen.FIXTURES)==5
    for key in ('SCALE','ATOL','RTOL','RMS_LIMIT','FIXTURES'):
        assert getattr(runner,key)==getattr(frozen,key)
    for name,digest in runner.SOURCE_SHA.items():
        assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
    a=struct.unpack('<f',struct.pack('<f',math.sqrt(frozen.SCALE)))[0]
    assert a==0.319471538066864 and struct.pack('<f',a).hex()=='c691a33e'
    for path in (ROOT/'fp32_prescale.py',ROOT/'run_prescale.py',ROOT/'make_prescale_handoff.py'):
        ast.parse(path.read_text(),feature_version=(3,10))
    print('PASS: single candidate delta; frozen185 loop/metrics/fixtures/thresholds; source hashes; Python3.10 syntax. No device execution.')

if __name__=='__main__': main()
