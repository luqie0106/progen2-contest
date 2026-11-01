#!/usr/bin/env python3
"""One saved-input diagnostic session. No benchmark, tuning, repair or full suite."""
import argparse
import csv
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import signal
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback

SCALE = float.fromhex('0x1.a20bd60185886p-4')
ARCHIVE_SHA = '43657ccd0ff63a4e450a4ad1330faf8b14dae8f9d2906c4b8120936e3fa7e0f6'
TENSOR_SHA = '9c4c33f61c8d3b07638f6dfe71d66cf8748eb0be2dc8bd99cebb9295ef23c985'
SOURCE_SHA = {
    'fp32_forward.py': '25ac73276eea3b8fa1a8bb7ca8d44be99447274977b206b058a4d9c4931bcad4',
    'run_correctness.py': '748c7d7491552984465a0b61ef28b6205c45eb3b9f99db4db76d4e87503f21cc',
    'probe_layout.py': 'ec6430f3c2b3a80c04ee568013d4fdfd8c71a06babfe057516179683b6115df6',
    'NUMERICAL_PROTOCOL.md': '8400467c49c89e6b5a977d52120b3e85e842334fea4fdad854d379cb625a2aec',
}
BUDGET_SECONDS = 900


class Pause(RuntimeError):
    pass


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(out, name, value):
    # Only the fresh run's own metadata is replaced; historical artifacts are read-only.
    path = out / name
    temp = path.with_name(path.name + '.writing')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temp.replace(path)


def git_snapshot(repo):
    def get(*args):
        return subprocess.check_output(['git', *args], cwd=repo, text=True).strip()
    return dict(head=get('rev-parse', 'HEAD'), branch=get('branch', '--show-current'),
                status=get('status', '--porcelain=v1', '--untracked-files=all'))


def canonical_bytes(torch, tensor):
    return bytes(tensor.detach().cpu().contiguous().view(torch.uint8).reshape(-1).tolist())


def bit_equal(torch, a, b):
    return a.shape == b.shape and a.dtype == b.dtype and canonical_bytes(torch, a) == canonical_bytes(torch, b)


def tensor_info(t):
    return dict(shape=list(t.shape), stride=list(t.stride()), offset=t.storage_offset(), dtype=str(t.dtype))


def save_tensors(torch, out, name, tensors):
    cpu = {key: value.detach().cpu() for key, value in tensors.items()}
    for key, value in cpu.items():
        if value.dtype != torch.float32 or not bool(torch.isfinite(value).all()):
            raise Pause('Nonfinite/non-FP32 diagnostic field: ' + name + '/' + key)
    torch.save(cpu, out / (name + '.pt'))
    return cpu


def compare(torch, a, b):
    a, b = a.detach().cpu().to(torch.float64), b.detach().cpu().to(torch.float64)
    diff = a - b
    return dict(max_abs=float(diff.abs().max()), rms=float(diff.square().mean().sqrt()),
                focus_signed=float(diff[14, 16]) if tuple(diff.shape) == (16, 96) else None)


def cache_text(root, name, extension):
    paths = sorted(root.rglob(name + '.' + extension))
    if len(paths) != 1:
        raise Pause('Ambiguous/missing current-run compiler artifact: ' + name + '.' + extension)
    return paths[0].read_text()


def worker(repo, source, out, bundle):
    state = dict(status='INCOMPLETE', original_verdict='NUMERICAL_FAILURE', decision='DIAGNOSE',
                 diagnostic_complete=False, step='identity', controls_completed=0,
                 performance_measured=False, full_suite_run=False, model_loaded=False)
    def checkpoint(step):
        state['step'] = step
        write(out, 'status.json', state)
        print('STAGE='+step, flush=True)
        if time.monotonic() - started > BUDGET_SECONDS:
            raise Pause('Session resource budget reached')
        if initial_git is not None and git_snapshot(repo) != initial_git:
            raise Pause('Server Git identity/workspace changed during session')
    started = time.monotonic()
    initial_git = None
    captured = {}
    comparisons = []
    try:
        assert source.is_relative_to(repo / 'data/fp32-flash-attention')
        if sha(source.with_suffix('.tar.gz')) != ARCHIVE_SHA or sha(source / 'failure_tensors.pt') != TENSOR_SHA:
            raise Pause('Saved failure archive/tensor identity mismatch')
        for name, expected in SOURCE_SHA.items():
            if sha(source / name) != expected or sha(bundle / name) != expected:
                raise Pause('Frozen original source/protocol mismatch: ' + name)
        from resource_preflight import preflight_resources
        checkpoint('preflight')
        preflight_resources(repo, out)  # unchanged resource checks; no live model-file dependency
        initial_git = git_snapshot(repo)
        write(out, 'git_before.json', initial_git)
        write(out, 'preflight_scope.json', dict(
            execution='standalone saved-input replay from checksum-pinned bundle',
            live_checkout_model_sources_required=False,
            reason='No integration/model module is imported from the live checkout',
            frozen_bundle_sources=SOURCE_SHA,
            installed_source_hashes_checked_against=str(source/'installed_hashes.json'),
            additional_gate='Both unmodified outputs must match saved FP32 bits before attribution'))
        installed_checks = {}
        for relative, expected in json.loads((source / 'installed_hashes.json').read_text()).items():
            actual = sha(Path('/opt/conda/lib/python3.10/site-packages') / relative)
            installed_checks[relative] = dict(expected=expected, actual=actual, matches=actual == expected)
            write(out, 'installed_identity_check.json', installed_checks)
            if actual != expected:
                raise Pause('Reviewed installed source changed: ' + relative)
        from build_capture import original_function, verify
        import ast
        clone = next(n for n in ast.parse((bundle / 'capture_forward.py').read_text()).body
                     if isinstance(n, ast.FunctionDef) and n.name == '_prefill_capture')
        verify(original_function((bundle / 'fp32_forward.py').read_text()), clone)
        write(out, 'source_ast_check.json', dict(original_arithmetic_ast_equal_after_removing_stores=True))
        checkpoint('load_saved_values')
        import torch
        import triton
        from torch.nn import functional as F
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from fp32_forward import forward
        from capture_forward import launch_capture, launch_tree
        if torch.get_default_dtype() != torch.float32 or torch.version.hip != '6.1.25065':
            raise Pause('Unexpected default dtype/HIP')
        props = torch.cuda.get_device_properties(0)
        if 'gfx936' not in getattr(props, 'gcnArchName', ''):
            raise Pause('Expected gfx936')
        saved = torch.load(source / 'failure_tensors.pt', map_location='cpu', weights_only=True)
        assert saved['case'] == dict(batch=1, q=32, kv=32, causal=False, fixture='large_logits', ordinal=9)
        q = torch.empty((1, 32, 16, 96), device='cuda:0').permute(0, 2, 1, 3)
        k = torch.empty((1, 32, 16, 96), device='cuda:0').permute(0, 2, 1, 3)
        v_storage = torch.full((1, 32, 4608), float('nan'), device='cuda:0')
        v = v_storage[:, :, 1536:3072].view(1, 32, 16, 96).permute(0, 2, 1, 3)
        inputs = dict(q=q, k=k, v=v)
        identity = {}
        for name, value in inputs.items():
            value.copy_(saved[name])
            saved_bits=canonical_bytes(torch,saved[name])
            actual_bits=canonical_bytes(torch,value)
            if actual_bits != saved_bits:
                raise Pause('Input logical FP32 bits changed: ' + name)
            identity[name] = dict(tensor_info(value), logical_sha256=hashlib.sha256(actual_bits).hexdigest(),
                                  saved_logical_sha256=hashlib.sha256(saved_bits).hexdigest(),
                                  saved_tensor_metadata=tensor_info(saved[name]), bitwise_equal=True)
        assert q.stride() == k.stride() == (49152, 96, 1536, 1)
        assert v.stride() == (147456, 96, 4608, 1) and v.storage_offset() == 1536
        write(out, 'input_identity.json', identity)
        write(out, 'environment.json', dict(python=sys.version, executable=sys.executable,
              torch=torch.__version__, triton=triton.__version__, hip=torch.version.hip, device=str(props),
              scale=SCALE, scale_hex=SCALE.hex(), resource_budget_seconds=BUDGET_SECONDS,
              temp_cache_environment={key: value for key, value in os.environ.items() if key in CACHE_ENV},
              original_sources=SOURCE_SHA, input_scope='stored failure only; no RNG calls'))
        with torch.inference_mode(), sdpa_kernel(SDPBackend.MATH):
            checkpoint('unmodified_replay')
            replay = {}
            checks = []
            for iteration in range(2):
                checkpoint('unmodified_replay_' + str(iteration))
                reference = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False, scale=SCALE)
                candidate = torch.full((1, 16, 32, 96), float('nan'), device=q.device)
                forward(q, k, v, scale=SCALE, causal=False, out=candidate)
                torch.cuda.synchronize()
                row = dict(iteration=iteration, reference_matches_saved=bit_equal(torch, reference, saved['reference']),
                           candidate_matches_saved=bit_equal(torch, candidate, saved['output']))
                checks.append(row)
                replay.update({'reference_' + str(iteration): reference, 'candidate_' + str(iteration): candidate})
            write(out, 'replay_checks.json', checks)
            save_tensors(torch, out, 'unmodified_replay', replay)
            if not all(row['reference_matches_saved'] and row['candidate_matches_saved'] for row in checks):
                raise Pause('Unmodified replay differs from saved values; no attribution attempted')
            original_ttir = cache_text(out / 'triton', '_prefill', 'ttir')
            original_llvm = cache_text(out / 'triton', '_prefill', 'llir')
            capture_shapes = dict(U=(16,32), S=(16,32), M=(16,), E=(16,32), L=(16,), N=(16,128), A=(16,))
            capture_checks = []
            capture_snapshots = []
            for iteration in range(2):
                checkpoint('capture_' + str(iteration))
                buffers = {name: torch.full(shape, float('nan'), device=q.device) for name, shape in capture_shapes.items()}
                observed_output = torch.full((1,16,32,96), float('nan'), device=q.device)
                launch_capture(q, k, v, observed_output, buffers, SCALE)
                torch.cuda.synchronize()
                snapshot = save_tensors(torch, out, 'capture_' + str(iteration), dict(buffers, output=observed_output))
                capture_snapshots.append(snapshot)
                capture_checks.append(dict(iteration=iteration,
                    all_output_bits_equal=bit_equal(torch, observed_output, replay['candidate_0'])))
                captured = buffers
            write(out, 'capture_checks.json', capture_checks)
            repeat_equal = all(bit_equal(torch, capture_snapshots[0][name], capture_snapshots[1][name])
                               for name in capture_snapshots[0])
            from ir_audit import audit
            ir = audit(original_ttir, cache_text(out/'triton','_prefill_capture','ttir'),
                       original_llvm, cache_text(out/'triton','_prefill_capture','llir'))
            ir.update(capture_repeat_bitwise=repeat_equal,
                      output_bitwise_match=all(row['all_output_bits_equal'] for row in capture_checks),
                      source_arithmetic_ast_equal=True)
            write(out, 'ir_faithfulness.json', ir)
            # Preserve actual current-run compilation text outside cache directories.
            for kernel in ('_prefill', '_prefill_capture'):
                for extension in ('ttir','ttgir','llir','amdgcn','json'):
                    (out/(kernel+'.'+extension)).write_text(cache_text(out/'triton',kernel,extension))
            if not all(ir[key] for key in ('ttir_arithmetic_equal','llvm_arithmetic_signature_equal',
                                           'capture_repeat_bitwise','output_bitwise_match')):
                raise Pause('Capture fidelity/IR audit failed; clone fields not attributed to original')
            state['capture_qualified'] = True
            focus_v = v[0,10]
            focus_ref = replay['reference_0'][0,10,:16]
            focus_candidate = replay['candidate_0'][0,10,:16]
            controls = {}
            def run_control(name, function, origin='independent_fp32_control'):
                if len(controls) >= 8:
                    raise Pause('Eight-control limit reached')
                results = []
                configurations = []
                for iteration in range(2):
                    checkpoint('control_' + name + '_' + str(iteration))
                    values = function()
                    configurations.append(values.pop('_configuration', {}))
                    torch.cuda.synchronize()
                    results.append(save_tensors(torch, out, name+'_'+str(iteration), values))
                if not all(bit_equal(torch, results[0][key], results[1][key]) for key in results[0]):
                    raise Pause('Control not bitwise repeatable: ' + name)
                if configurations[0] != configurations[1]:
                    raise Pause('Control configuration changed between repeats: ' + name)
                record = dict(name=name, origin=origin, repeats=2,
                              configuration=configurations[0], scale=SCALE,
                              input_logical_sha256={key:value['logical_sha256'] for key,value in identity.items()},
                              output_vs_reference=compare(torch, results[0]['O'], focus_ref),
                              output_vs_candidate=compare(torch, results[0]['O'], focus_candidate))
                if 'S' in results[0]:
                    record['score_vs_capture'] = compare(torch, results[0]['S'], captured['S'])
                    record['score_bitwise_matches_capture'] = bit_equal(torch, results[0]['S'], captured['S'])
                comparisons.append(record)
                controls[name] = results[0]
                state['controls_completed'] = len(controls)
                write(out, 'control_comparisons.json', comparisons)
                return record
            def qk_chain(pre=False, padded=False):
                x,y = q,k
                factor = None
                if padded:
                    x,y = F.pad(x,(0,32)),F.pad(y,(0,32))
                if pre:
                    factor=struct.unpack('<f',struct.pack('<f',math.sqrt(SCALE)))[0]
                    x,y=x*factor,y*factor
                raw = torch.matmul(x,y.transpose(-1,-2))
                score = raw if pre else raw*SCALE
                probability = F.softmax(score,dim=-1)
                output = torch.matmul(probability,v)
                return dict(U=raw[0,10,:16],S=score[0,10,:16],P=probability[0,10,:16],O=output[0,10,:16],
                            _configuration=dict(pre_scale=pre, padded=padded, q=tensor_info(x),k=tensor_info(y),
                                                factor=factor, factor_f32_hex=struct.pack('<f',factor).hex() if factor is not None else None))
            post = run_control('post_scale_d96', lambda: qk_chain())
            pre = run_control('pre_scale_d96', lambda: qk_chain(pre=True))
            score_matched = post['score_bitwise_matches_capture'] or pre['score_bitwise_matches_capture']
            if not score_matched:
                padded = run_control('post_scale_d128', lambda: qk_chain(padded=True))
                score_matched = padded['score_bitwise_matches_capture']
            def fixed_score():
                p=F.softmax(captured['S'],dim=-1)
                return dict(P=p,O=torch.matmul(p,focus_v))
            run_control('fixed_S_softmax_PV',fixed_score)
            def fixed_exp():
                m=captured['S'].max(dim=-1,keepdim=True).values
                e=torch.exp(captured['S']-m)
                l=e.sum(dim=-1,keepdim=True)
                p=e/l
                return dict(M=m.squeeze(-1),E=e,L=l.squeeze(-1),P=p,O=torch.matmul(p,focus_v))
            run_control('fixed_S_exp_sum_PV',fixed_exp)
            def captured_weights(divide_first):
                e,l=captured['E'],captured['L'][:,None]
                if divide_first:
                    p=e/l
                    return dict(P=p,O=torch.matmul(p,focus_v))
                n=torch.matmul(e,focus_v)
                return dict(N=n,O=n/l)
            run_control('captured_E_PV_then_div',lambda:captured_weights(False))
            run_control('captured_E_div_then_PV',lambda:captured_weights(True))
            if not score_matched:
                def tree_control():
                    raw=torch.full((16,32),float('nan'),device=q.device)
                    scores=torch.full_like(raw,float('nan'))
                    launch_tree(q,k,raw,scores,SCALE)
                    p=F.softmax(scores,dim=-1)
                    return dict(U=raw,S=scores,P=p,O=torch.matmul(p,focus_v))
                run_control('independent_tree_qk',tree_control,'independent_FP32_tree_not_original_dot')
                for extension in ('ttir','ttgir','llir','amdgcn','json'):
                    (out/('_tree_qk.'+extension)).write_text(cache_text(out/'triton','_tree_qk',extension))
            export_scores(torch,out,captured,controls)
            checkpoint('optional_dispatch_observation')
            observe_dispatch(torch,F,inputs,replay['reference_0'],out)
            for name,value in inputs.items():
                if not bit_equal(torch,value,saved[name]):
                    raise Pause('Input modified during diagnosis: '+name)
            write(out,'git_after.json',git_snapshot(repo))
            checkpoint('capture_complete')
            state.update(diagnostic_complete=True, decision='DIAGNOSE',
                         reason='Bounded data capture complete; offline causal review still required',
                         attribution='Qualified diagnostic clone plus independently labeled controls; '
                                     'not proof of historical vendor intermediates')
    except Exception as exc:
        traceback.print_exc()
        state.update(decision='PAUSE', reason=str(exc), exception_type=type(exc).__name__)
    write(out,'status.json',state)
    (out/'diagnostic_report.md').write_text(
        '# FP32 分段数值诊断采集记录\n\n'
        '## Confirmed\n\n原数值结论保持 NUMERICAL_FAILURE；没有性能测试或完整185组重验。\n\n'
        '```json\n'+json.dumps(state,ensure_ascii=False,indent=2)+'\n```\n\n'
        '## Inferred\n\n完成采集仅允许离线审查，不自动证明根因或授权修正/集成。\n\n'
        '## Unknown\n\n历史厂商内部中间值、完整协议正确性、净性能和模型一致性仍未确认。\n'
        '独立控制、派生 E/L 与受观测调用必须分别标注；详见原始 tensor、IR 和逐控制链记录。\n')


def observe_dispatch(torch,F,inputs,reference,out):
    try:
        from torch.utils._python_dispatch import TorchDispatchMode
    except ImportError as exc:
        write(out,'dispatch_observation.json',dict(attempted=False,internal_values_available=False,reason=str(exc)))
        return
    records=[]
    snapshots={}
    limit_hit=[False]
    class Observe(TorchDispatchMode):
        def __torch_dispatch__(self,func,types,args=(),kwargs=None):
            result=func(*args,**(kwargs or {}))
            name=str(func)
            selected=any(key in name for key in ('aten.bmm.','aten.mul.','aten._softmax.','aten._scaled_dot_product'))
            if selected and len(records)>=24:
                limit_hit[0]=True
            if selected and len(records)<24:
                item=dict(operator=name,ordinal=len(records),origin='current_dispatch_observed_call_not_historic_internals',outputs=[])
                values=result if isinstance(result,(tuple,list)) else [result]
                for index,value in enumerate(values):
                    if isinstance(value,torch.Tensor):
                        key='op'+str(len(records))+'_'+str(index)
                        snapshots[key]=value.detach().cpu().clone()
                        item['outputs'].append(dict(key=key,**tensor_info(value)))
                records.append(item)
            return result
    with Observe():
        observed=F.scaled_dot_product_attention(inputs['q'],inputs['k'],inputs['v'],
                    dropout_p=0.0,is_causal=False,scale=SCALE)
    same=bit_equal(torch,observed,reference)
    names=[row['operator'] for row in records]
    visible=any('aten.bmm.' in n for n in names) and any('aten._softmax.' in n for n in names)
    torch.save(dict(observed_outputs=snapshots,final_output=observed.cpu()),out/'dispatch_observation.pt')
    write(out,'dispatch_observation.json',dict(attempted=True,records=records,
          final_bitwise_equal_reference=same,internal_values_available=same and visible and not limit_hit[0],
          observation_limit_hit=limit_hit[0],
          origin='this observed call only; dispatch observation may affect path; no forced decomposition/backend change',
          opaque_or_unqualified=not(same and visible and not limit_hit[0])))


def export_scores(torch,out,captured,controls):
    data={name:tensor.detach().cpu() for name,tensor in captured.items()}
    l=float(data['L'][14])
    fields=['key','capture_U','capture_S','capture_E','derived_E_div_L']
    score_controls=[name for name,values in controls.items() if 'S' in values]
    fields += ['independent_'+name+'_S' for name in score_controls]
    with (out/'scores_head10_query14.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        for key in range(32):
            row=dict(key=key,capture_U=float(data['U'][14,key]),capture_S=float(data['S'][14,key]),
                     capture_E=float(data['E'][14,key]),derived_E_div_L=float(data['E'][14,key])/l)
            for name in score_controls:row['independent_'+name+'_S']=float(controls[name]['S'][14,key])
            writer.writerow(row)
    write(out,'score_labels.json',dict(capture='qualified diagnostic clone; not historical native internals',
          derived_E_div_L='offline FP64 ratio of saved FP32 weights/sum; not original pre-PV tensor',
          independent='explicit controls; not claimed vendor SDPA intermediates'))


CACHE_ENV = dict(TMPDIR='tmp',TRITON_CACHE_DIR='triton',TORCH_EXTENSIONS_DIR='extensions',
                 XDG_CACHE_HOME='cache',TORCHINDUCTOR_CACHE_DIR='inductor',TRITON_DUMP_DIR='triton-dumps',
                 CUDA_CACHE_PATH='cuda-cache',MIOPEN_CUSTOM_CACHE_DIR='miopen',MIOPEN_USER_DB_PATH='miopen-db')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo',type=Path,default=Path('/root/progen2-contest'))
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--out',type=Path)
    args=parser.parse_args()
    repo=args.repo.resolve(strict=True)
    home=Path('/public/home/xdzs2026_b0651').resolve(strict=True)
    root=(repo/'data/fp32-flash-attention').resolve(strict=True)
    if not repo.is_relative_to(home) or not root.is_relative_to(home):parser.error('Persistent-home paths required')
    source=root/'20261101T014445Z-correctness-t8v7b9hk'
    bundle=Path(__file__).resolve().parent
    if args.worker:
        out=args.out.resolve(strict=True)
        if not out.is_relative_to(root):parser.error('Worker artifacts must stay in persistent data root')
        worker(repo,source,out,bundle)
        return
    import datetime
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    out=Path(tempfile.mkdtemp(prefix=stamp+'-diagnose-',dir=root))
    for name,child in CACHE_ENV.items():
        path=out/child
        path.mkdir()
        os.environ[name]=str(path)
    tempfile.tempdir=os.environ['TMPDIR']
    os.environ['PYTHONDONTWRITEBYTECODE']='1'
    os.environ['PYTORCH_TUNABLEOP_ENABLED']='0'
    os.environ['PYTORCH_TUNABLEOP_TUNING']='0'
    for file in bundle.iterdir():
        if file.is_file() and file.suffix in ('.py','.md','.json'):
            (out/file.name).write_bytes(file.read_bytes())
    write(out,'source_manifest.json',{p.name:sha(p) for p in sorted(out.iterdir()) if p.is_file()})
    write(out,'status.json',dict(status='INCOMPLETE',original_verdict='NUMERICAL_FAILURE',decision='DIAGNOSE',
                                diagnostic_complete=False,step='worker_start',performance_measured=False))
    print('DIRECTORY='+str(out),flush=True)
    print('LOG='+str(out/'run.log'),flush=True)
    with (out/'run.log').open('wb') as log:
        proc=subprocess.Popen([sys.executable,'-B',str(out/'run_diagnose.py'),'--worker','--repo',str(repo),'--out',str(out)],
                              cwd=repo,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        try:
            code=proc.wait(timeout=BUDGET_SECONDS)
            if code!=0:
                state=json.loads((out/'status.json').read_text())
                state.update(decision='PAUSE',diagnostic_complete=False,reason='Worker failed',exit_code=code)
                write(out,'status.json',state)
        except subprocess.TimeoutExpired:
            # Only this session's own newly-created process group is terminated.
            try:os.killpg(proc.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            termination_confirmed=True
            try:proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                try:os.killpg(proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                try:proc.wait(timeout=10)
                except subprocess.TimeoutExpired:termination_confirmed=False
            write(out,'status.json',dict(status='INCOMPLETE',original_verdict='NUMERICAL_FAILURE',decision='PAUSE',
                  diagnostic_complete=False,reason='900-second resource budget reached; stop sent only to own process group',
                  termination_confirmed=termination_confirmed,
                  performance_measured=False))
    if not (out/'diagnostic_report.md').exists():
        (out/'diagnostic_report.md').write_text('# Diagnostic stopped\n\nSee status.json and run.log. '
             'No numerical acceptance or performance claim. All partial files/cache retained.\n')
    write(out,'artifact_manifest.json',{p.name:dict(bytes=p.stat().st_size,sha256=sha(p))
                                      for p in sorted(out.iterdir()) if p.is_file()})
    archive=out.with_suffix('.tar.gz')
    with archive.open('xb') as stream,tarfile.open(fileobj=stream,mode='w:gz') as tar:
        for file in sorted(out.iterdir()):
            if file.is_file():tar.add(file,arcname=out.name+'/'+file.name)
    print('STATUS='+(out/'status.json').read_text().strip())
    print('ARCHIVE='+str(archive))
    print('ARCHIVE_SHA256='+sha(archive))


if __name__=='__main__':
    main()
