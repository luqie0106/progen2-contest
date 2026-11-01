#!/usr/bin/env python3
"""Audit one returned diagnostic using saved bytes only; no Torch or device work."""
import argparse
import ast
import collections
import hashlib
import importlib.util
import io
import itertools
import json
import math
from pathlib import Path
import pickle
import struct
import subprocess
import tarfile
import zipfile

RUN = '20261101T035354Z-diagnose-ip74m3oq'
COMMIT = '836321ec2330c9180401d8fa1d3b39b724da5b2c'
ORIGINALS = {'fp32_forward.py','run_correctness.py','probe_layout.py','NUMERICAL_PROTOCOL.md'}


class Tensor:
    def __init__(self, storage, offset, shape, stride, requires_grad, hooks):
        assert not requires_grad and not hooks
        self.storage,self.offset,self.shape,self.stride=storage,offset,shape,stride
    def value(self, index):
        return self.storage[self.offset+sum(i*s for i,s in zip(index,self.stride))]


def load_tensors(path):
    with zipfile.ZipFile(path) as archive:
        prefix=next(n.rsplit('/',1)[0] for n in archive.namelist() if n.endswith('/data.pkl'))
        assert archive.read(prefix+'/byteorder')==b'little'
        class Reader(pickle.Unpickler):
            def find_class(self,module,name):
                if (module,name)==('torch._utils','_rebuild_tensor_v2'):return Tensor
                if (module,name)==('torch','FloatStorage'):return 'f32-storage'
                if (module,name)==('collections','OrderedDict'):return collections.OrderedDict
                raise pickle.UnpicklingError('Unapproved global '+module+'.'+name)
            def persistent_load(self,pid):
                kind,dtype,key,location,count=pid
                assert kind=='storage' and dtype=='f32-storage' and location=='cpu'
                assert isinstance(key,str) and key.isdigit() and 0<count<2_000_000
                raw=archive.read(prefix+'/data/'+key)
                assert len(raw)==4*count
                return struct.unpack('<'+str(count)+'f',raw)
        return Reader(io.BytesIO(archive.read(prefix+'/data.pkl'))).load()


def values(tensor):
    result=[tensor.value(index) for index in itertools.product(*(range(n) for n in tensor.shape))]
    assert all(math.isfinite(value) for value in result)
    return result


def bits(numbers):
    return struct.pack('<'+str(len(numbers))+'f',*numbers)


def tile(tensor):
    assert tensor.shape==(1,16,32,96)
    return [tensor.value((0,10,q,d)) for q in range(16) for d in range(96)]


def stats(a,b):
    assert len(a)==len(b)
    error=[x-y for x,y in zip(a,b)]
    return dict(max_abs=max(abs(x) for x in error), rms=math.sqrt(math.fsum(x*x for x in error)/len(error)),
                bitwise_equal=bits(a)==bits(b),
                focus_signed=error[14*96+16] if len(error)==16*96 else None)


def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    loaded=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


def review(repo):
    directory=repo/'data/fp32-flash-attention'/RUN
    original=repo/'data/fp32-flash-attention/20261101T014445Z-correctness-t8v7b9hk'
    archive=directory.with_suffix('.tar.gz')
    with tarfile.open(archive) as package:
        files=[entry for entry in package.getmembers() if entry.isfile()]
        for entry in files:
            relative=Path(entry.name).relative_to(RUN)
            assert '..' not in relative.parts
            assert package.extractfile(entry).read()==(directory/relative).read_bytes(),relative
    for name,item in json.loads((directory/'artifact_manifest.json').read_text()).items():
        data=(directory/name).read_bytes()
        assert len(data)==item['bytes'] and hashlib.sha256(data).hexdigest()==item['sha256'],name
    for name,digest in json.loads((directory/'source_manifest.json').read_text()).items():
        assert hashlib.sha256((directory/name).read_bytes()).hexdigest()==digest,name
    identity=json.loads((directory/'handoff_identity.json').read_text())
    assert identity['diagnostic_commit']==COMMIT
    for name,digest in identity['files'].items():
        data=(directory/name).read_bytes()
        assert hashlib.sha256(data).hexdigest()==digest,name
        relative='experiments/fp32_flash_attention/'+('' if name in ORIGINALS else 'diagnose/')+name
        assert subprocess.check_output(['git','show',COMMIT+':'+relative],cwd=repo)==data,name
    assert (directory/'git_before.json').read_bytes()==(directory/'git_after.json').read_bytes()
    installed=json.loads((directory/'installed_identity_check.json').read_text())
    assert all(entry['matches'] for entry in installed.values())
    state=json.loads((directory/'status.json').read_text())
    assert state['diagnostic_complete'] and state['capture_qualified'] and state['controls_completed']==6
    assert not state['performance_measured'] and not state['full_suite_run']
    build=module('verified_capture_builder',directory/'build_capture.py')
    captured_function=next(n for n in ast.parse((directory/'capture_forward.py').read_text()).body
                           if isinstance(n,ast.FunctionDef) and n.name=='_prefill_capture')
    build.verify(build.original_function((directory/'fp32_forward.py').read_text()),captured_function)
    ir=module('verified_ir_audit',directory/'ir_audit.py')
    actual_ir=ir.audit((directory/'_prefill.ttir').read_text(),(directory/'_prefill_capture.ttir').read_text(),
                       (directory/'_prefill.llir').read_text(),(directory/'_prefill_capture.llir').read_text())
    saved_ir=json.loads((directory/'ir_faithfulness.json').read_text())
    for key,value in actual_ir.items():assert value==saved_ir[key],key
    assert actual_ir['ttir_arithmetic_equal'] and actual_ir['llvm_arithmetic_signature_equal']
    raw=load_tensors(original/'failure_tensors.pt')
    assert hashlib.sha256((original/'failure_tensors.pt').read_bytes()).hexdigest()==identity['source_tensor_sha256']
    input_identity=json.loads((directory/'input_identity.json').read_text())
    for name in ('q','k','v'):
        digest=hashlib.sha256(bits(values(raw[name]))).hexdigest()
        assert digest==input_identity[name]['logical_sha256']==input_identity[name]['saved_logical_sha256']
    replay=load_tensors(directory/'unmodified_replay.pt')
    for iteration in (0,1):
        assert bits(values(replay['reference_'+str(iteration)]))==bits(values(raw['reference']))
        assert bits(values(replay['candidate_'+str(iteration)]))==bits(values(raw['output']))
    capture=load_tensors(directory/'capture_0.pt')
    repeated=load_tensors(directory/'capture_1.pt')
    assert capture.keys()==repeated.keys()
    for name in capture:assert bits(values(capture[name]))==bits(values(repeated[name])),name
    assert bits(values(capture['output']))==bits(values(raw['output']))
    assert all(value==0 for value in values(capture['A']))
    assert all(value>0 for value in values(capture['L']))
    assert all(capture['N'].value((q,d))==0 for q in range(16) for d in range(96,128))
    reference,candidate=tile(raw['reference']),tile(raw['output'])
    control_records=json.loads((directory/'control_comparisons.json').read_text())
    controls={}
    audited=[]
    for record in control_records:
        name=record['name']
        zero=load_tensors(directory/(name+'_0.pt'))
        one=load_tensors(directory/(name+'_1.pt'))
        assert zero.keys()==one.keys()
        for field in zero:assert bits(values(zero[field]))==bits(values(one[field])),(name,field)
        assert zero['O'].shape==(16,96)
        result=dict(name=name,recorded_scope='head10/query0..15/outputD0..95',
                    output_vs_reference=stats(values(zero['O']),reference),
                    output_vs_candidate=stats(values(zero['O']),candidate),all_fields_repeat_bitwise=True)
        for label in ('output_vs_reference','output_vs_candidate'):
            for metric,value in record[label].items():
                actual=result[label][metric]
                if value is None:assert actual is None
                else:assert math.isclose(actual,value,rel_tol=1e-12,abs_tol=1e-18),(name,label,metric)
        if 'S' in zero:
            assert zero['S'].shape==(16,32)
            result['score_vs_capture']=stats(values(zero['S']),values(capture['S']))
            assert result['score_vs_capture']['bitwise_equal']==record['score_bitwise_matches_capture']
        controls[name]=zero
        audited.append(result)
    assert set(controls)=={'post_scale_d96','pre_scale_d96','fixed_S_softmax_PV','fixed_S_exp_sum_PV',
                           'captured_E_PV_then_div','captured_E_div_then_PV'}
    post,pre=controls['post_scale_d96'],controls['pre_scale_d96']
    raw_dot=stats(values(post['U']),values(capture['U']))
    assert raw_dot['bitwise_equal']
    assert stats(values(post['S']),values(capture['S']))['bitwise_equal']
    assert stats(values(pre['O']),reference)['bitwise_equal']
    capture_n=[capture['N'].value((q,d)) for q in range(16) for d in range(96)]
    pv_n=stats(values(controls['captured_E_PV_then_div']['N']),capture_n)
    fixed=controls['fixed_S_exp_sum_PV']
    stages={field:stats(values(fixed[field]),values(capture[field])) for field in ('M','E','L')}
    leading=[]
    for key in (1,21):
        leading.append(dict(key=key,post_score=post['S'].value((14,key)),pre_score=pre['S'].value((14,key)),
                            post_probability=post['P'].value((14,key)),pre_probability=pre['P'].value((14,key)),
                            captured_E=capture['E'].value((14,key))))
    post_gap=leading[0]['post_score']-leading[1]['post_score']
    pre_gap=leading[0]['pre_score']-leading[1]['pre_score']
    probability_propagation=math.fsum((pre['P'].value((14,k))-post['P'].value((14,k)))*raw['v'].value((0,10,k,16))
                                    for k in range(32))
    observed=pre['O'].value((14,16))-post['O'].value((14,16))
    return dict(run=RUN,diagnostic_commit=COMMIT,
                archive_sha256=hashlib.sha256(archive.read_bytes()).hexdigest(),archived_files=len(files),
                diagnosis_capture_complete=True,original_numerical_verdict='NUMERICAL_FAILURE',
                frozen_protocol_passed=False,performance_measured=False,new_device_runs_in_this_review=False,
                git_context=json.loads((directory/'git_before.json').read_text()),
                original_inputs_bitwise_restored=True,original_and_reference_full_replay_bitwise=True,
                capture_all_fields_repeat_bitwise=True,capture_output_full_bitwise_equal=True,
                ir_audit=actual_ir,controls=audited,raw_dot_vs_post_control=raw_dot,
                pv_numerator_vs_same_weights_control=pv_n,fixed_score_M_E_L_vs_capture=stages,
                leading_keys=leading,post_gap=post_gap,pre_gap=pre_gap,gap_change=pre_gap-post_gap,
                probability_difference_propagated_in_fp64=probability_propagation,
                actual_pre_minus_post_output=observed,
                remaining_fp32_PV_residual=observed-probability_propagation,
                focus_reference=reference[14*96+16],focus_candidate=candidate[14*96+16],
                focus_post_control=post['O'].value((14,16)),focus_pre_control=pre['O'].value((14,16)),
                dispatch_observation=json.loads((directory/'dispatch_observation.json').read_text()),
                limitations=['pre-scale bitwise reference match covers only saved head10/query0..15 tile (1536 outputs)',
                             'vendor Math SDPA actual internal scores/probabilities remain opaque',
                             'qualified clone checks do not prove all historical intermediate bits',
                             'independent pre-scale Triton kernel and full185 suite are not implemented/tested here'])


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,required=True)
    args=parser.parse_args()
    print(json.dumps(review(args.repo.resolve()),indent=2,ensure_ascii=False))
