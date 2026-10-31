"""CPU-only simulated orchestration/statistics/ABI checks. No Torch or HIP run."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from fc_out_perf_screen import Router,TARGET,LOAD,ROOT,paired,review_audit,summarize,measure,preload_context,SYSTEM_FFI_PRELOAD
from fc_out_perf_native import NativePair


def rows(other='B',savings=None,comparison='end_to_end',metric='wall_ms'):
    values=savings if savings is not None else [5]*8
    return [dict(comparison=comparison,block=block,variant=v,**{metric:100+block*2+position*3-(saving if v==other else 0)})
            for block,saving in enumerate(values) for position,v in enumerate(('A',other,other,'A'))]


class ScreenChecks(unittest.TestCase):
    def test_empty_preload(self):
        self.assertEqual(preload_context({}),dict(raw='',libraries=[]))

    def test_reported_system_ffi_preserved_and_fingerprinted(self):
        path=Path('/fake/libffi.so.8.1.0')
        maps='1000-2000 r-xp 00000000 08:00 123 /fake/libffi.so.8.1.0\n'
        with patch('fc_out_perf_screen.Path.resolve',return_value=path),patch('fc_out_perf_screen.Path.read_text',return_value=maps),patch('fc_out_perf_screen.Path.read_bytes',return_value=b'fake-ffi'):
            result=preload_context({'LD_PRELOAD':SYSTEM_FFI_PRELOAD})
        self.assertEqual(result['raw'],SYSTEM_FFI_PRELOAD)
        self.assertEqual(result['libraries'][0]['resolved'],str(path))
        self.assertEqual(len(result['libraries'][0]['sha256']),64)

    def test_other_or_additional_preloads_rejected(self):
        for value in ('/tmp/profiler.so',SYSTEM_FFI_PRELOAD+':/tmp/profiler.so',SYSTEM_FFI_PRELOAD+' /tmp/profiler.so'):
            with self.assertRaisesRegex(ValueError,'Unreviewed LD_PRELOAD'):preload_context({'LD_PRELOAD':value})

    def test_missing_loaded_ffi_rejected(self):
        with patch('fc_out_perf_screen.Path.resolve',return_value=Path('/fake/libffi.so')),patch('fc_out_perf_screen.Path.read_text',return_value=''):
            with self.assertRaisesRegex(ValueError,'not found'):preload_context({'LD_PRELOAD':SYSTEM_FFI_PRELOAD})

    def test_abba_cancels_linear_drift(self):
        result=paired(rows(),'end_to_end','wall_ms')
        self.assertEqual(result['paired_saving']['mean'],5)
        self.assertTrue(result['stable_positive'])

    def test_no_gain_and_regression_stop(self):
        for saving in (0,-2):self.assertFalse(paired(rows(savings=[saving]*8),'end_to_end','wall_ms')['stable_positive'])

    def test_second_half_regression_is_unstable(self):
        result=paired(rows(savings=[20]*4+[.1,.1,.1,-1]),'end_to_end','wall_ms')
        self.assertGreater(result['positive_blocks']/8,.75)
        self.assertFalse(result['stable_positive'])

    def test_missing_leg_is_invalid(self):
        with self.assertRaisesRegex(ValueError,'ABBA'):paired(rows()[:-1],'end_to_end','wall_ms')

    def test_router_restores_all_modules_and_exception(self):
        class Linear:
            def __init__(self,n):self.n=n;self.weight=NS(shape=(1536,6144),dtype='float32');self.bias=object()
            def forward(self,x):
                seen.append((self.n,state.enabled))
                if x.fail:raise RuntimeError('device-call failed')
                return self.n
        class ProGenMLP:
            def __init__(self,n):self.fc_out=Linear(n)
        class State:
            enabled=False
            def is_enabled(self):return self.enabled
            def tuning_is_enabled(self):return False
            def enable(self,value):self.enabled=value
        state=State();seen=[];modules=[('transformer.h.0.mlp',ProGenMLP(0)),('transformer.h.1.mlp',ProGenMLP(1))]
        model=NS(named_modules=lambda:iter(modules));torch=NS(nn=NS(Linear=Linear),float32='float32')
        router=Router(torch,state,model,[p+'.fc_out' for p,m in modules])
        x=NS(shape=(8,1,6144),is_contiguous=lambda:True,fail=False)
        router.use('B')
        for p,m in modules:m.fc_out.forward(x)
        router.use('C');modules[1][1].fc_out.forward(x)
        router.use('B');x.fail=True
        with self.assertRaisesRegex(RuntimeError,'device-call'):modules[1][1].fc_out.forward(x)
        self.assertFalse(state.enabled);router.close()
        self.assertEqual(seen[:3],[(0,True),(1,True),(1,False)])
        self.assertTrue(all('forward' not in m.fc_out.__dict__ for p,m in modules))

    def fixture(self,root,saving):
        (root/'audit').mkdir();(root/'native_audit').mkdir();(root/'measure').mkdir()
        paths=[TARGET,'transformer.h.1.mlp.fc_out'];expected=[dict(phase='setup',a='0x10',b='0x20',c='0x30',selected=False)]
        for phase in ('A','B','C'):
            expected.extend(dict(phase=phase,a='0x10',b='0x20',c='0x30',selected=phase=='B') for _ in range(14))
        expected.extend(dict(phase='native_'+v,a='0x10',b='0x20',c='0x30',selected=v=='B') for v in ('A','B'))
        native=[]
        for event in expected:
            if event['selected']:native.append('rocblas_gemm_ex,T,N,1536,8,6144,1,0x10,f32_r,6144,0x20,f32_r,6144,1,0x30,f32_r,1536,0x30,f32_r,1536,f32_r,1,8880,none,atomics_allowed')
            else:native.append('rocblas_sgemm,T,N,1536,8,6144,1,0x10,6144,0x20,6144,1,0x30,1536,atomics_allowed')
        (root/'audit/rocblas-trace.log').write_text('\n'.join(native[:-2])+'\n')
        (root/'native_audit/rocblas-trace.log').write_text('\n'.join(native[-2:])+'\n')
        common=dict(proof_sha256='fake',torch='fake',torch_git='fake',hip='fake',device='fake',loaded_libraries=['fake'],fc_out_paths=paths,native_library_version='fake',ld_preload=dict(raw='',libraries=[]))
        (root/'audit/result.json').write_text(json.dumps(dict(status='completed',expected_native=expected[:-2],**common)))
        (root/'native_audit/result.json').write_text(json.dumps(dict(status='completed',expected_native=expected[-2:],**common)))
        e2e=rows(savings=[saving]*8)+rows('C',[-1]*8,'route_control')
        load=next(x for x in json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads'] if x['id']==LOAD)
        for row in e2e:row['outputs']=[s[:8] for s in load['reference_outputs']]
        micro=rows(comparison='native',metric='gemm_event_us')
        for row in micro:
            for key in ('bias_event_us','native_api_submit_us','bias_api_submit_us','instrumented_wall_us'):row[key]=10
        linear=rows(comparison='linear_route',metric='host_submit_us')+rows('C',[-1]*8,'linear_wrap','host_submit_us')
        for row in linear:row['linear_event_us']=10
        (root/'config.json').write_text(json.dumps(dict(blocks=8)))
        (root/'measure/result.json').write_text(json.dumps(dict(status='completed',timing_complete=True,micro_samples=micro,linear_samples=linear,e2e_samples=e2e,
            profiler_used=False,blas_logging=False,toggle_samples=[dict(variant=v,two_setters_ns=10) for v in ('B','C')],**common)))

    def test_micro_gain_never_overrides_e2e_regression(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root,-2)
            with contextlib.redirect_stdout(io.StringIO()):result=summarize(root)
            self.assertTrue(result['native_micro']['gemm_event_us']['stable_positive'])
            self.assertEqual(result['decision'],'stop_this_direction')

    def test_positive_e2e_plans_only(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root,5)
            with contextlib.redirect_stdout(io.StringIO()):result=summarize(root)
            self.assertEqual(result['decision'],'plan_full_numerical_acceptance')
            self.assertFalse(result['full_workload_tested'])
            self.assertEqual(result['numerical_acceptance'],'not_assessed')

    def test_audit_pointer_or_extra_fixed_call_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root,5);path=root/'audit/rocblas-trace.log'
            path.write_text(path.read_text().replace('0x10','0x99',1))
            with self.assertRaisesRegex(ValueError,'pointer'):review_audit(root)

    def test_private_log_truncation_cannot_pass_model_audit(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root,5)
            (root/'audit/rocblas-trace.log').write_bytes((root/'native_audit/rocblas-trace.log').read_bytes())
            with self.assertRaisesRegex(ValueError,'expected 43, captured 2'):review_audit(root)

    def test_native_audit_pointer_mismatch_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root,5);path=root/'native_audit/rocblas-trace.log'
            path.write_text(path.read_text().replace('0x10','0x99',1))
            with self.assertRaisesRegex(ValueError,'pointer'):review_audit(root)

    def test_environment_drift_invalidates_summary(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root,5);path=root/'measure/result.json';r=json.loads(path.read_text());r['hip']='different';path.write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError,'environment'):summarize(root)

    def test_preload_drift_invalidates_summary(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root,5);path=root/'measure/result.json';r=json.loads(path.read_text());r['ld_preload']=dict(raw=SYSTEM_FFI_PRELOAD,libraries=[]);path.write_text(json.dumps(r))
            with self.assertRaisesRegex(ValueError,'environment differs: ld_preload'):summarize(root)

    def test_simulated_measurement_separates_bias_events_and_uninstrumented_model(self):
        clock=NS(us=0,phase='micro',enabled=False)
        class Event:
            def __init__(self,**kwargs):pass
            def record(self):
                if clock.phase=='model':raise AssertionError('Device events entered model timing path')
                self.at=clock.us
            def elapsed_time(self,end):return (end.at-self.at)/1000
        class State:
            def enable(self,value):clock.enabled=value
            def is_enabled(self):return clock.enabled
            def tuning_is_enabled(self):return False
        class Pair:
            version='mock'
            def __init__(self,*args):pass
            def prepare(self):clock.us+=1
            def launch(self,variant):clock.us+=10 if variant=='A' else 8
            def close(self):pass
        state=State();x=NS(shape=(8,1,6144),is_contiguous=lambda:True)
        def linear(*args):clock.us+=10 if clock.enabled else 12;return object()
        torch=NS(cuda=NS(Event=Event,synchronize=lambda:None),inference_mode=contextlib.nullcontext,
                 nn=NS(functional=NS(linear=linear)))
        load=next(x for x in json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads'] if x['id']==LOAD)
        class Solution:
            def reset(self):pass
            def generate(self,prefixes,steps):return [s[:steps] for s in load['reference_outputs']]
        class ModelRouter:
            def use(self,variant):pass
            def close(self):pass
        def loader(*args):clock.phase='model';return Solution(),ModelRouter(),load
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);(root/'measure').mkdir();report={}
            with patch('fc_out_perf_screen.inputs_and_context',return_value=(torch,state,{'library_version':'mock'},{},x,object(),object())),patch('fc_out_perf_screen.NativePair',Pair),patch('fc_out_perf_screen.load_model',side_effect=loader),contextlib.redirect_stdout(io.StringIO()):
                measure(dict(run=str(root),blocks=8,micro_inner=2,warmup=1),report)
            self.assertEqual(len(report['micro_samples']),32)
            self.assertEqual(len(report['linear_samples']),64)
            self.assertEqual(len(report['e2e_samples']),64)
            for row in report['micro_samples']:
                self.assertEqual(row['bias_event_us'],1)
                self.assertEqual(row['gemm_event_us'],10 if row['variant']=='A' else 8)
            self.assertFalse(report['profiler_used']);self.assertFalse(report['blas_logging'])
            self.assertFalse(clock.enabled)


class NativeChecks(unittest.TestCase):
    def test_native_abi_and_same_pointers_without_hardware(self):
        header='''#if defined(rocblas_ILP64)
typedef int64_t rocblas_int;
#else
typedef int32_t rocblas_int;
#endif
rocblas_status rocblas_sgemm(rocblas_handle h,rocblas_operation ta,rocblas_operation tb,rocblas_int m,rocblas_int n,rocblas_int k,const float* alpha,const float* a,rocblas_int lda,const float* b,rocblas_int ldb,const float* beta,float* c,rocblas_int ldc);
rocblas_status rocblas_gemm_ex(rocblas_handle h,rocblas_operation ta,rocblas_operation tb,rocblas_int m,rocblas_int n,rocblas_int k,const void* alpha,const void* a,rocblas_datatype at,rocblas_int lda,const void* b,rocblas_datatype bt,rocblas_int ldb,const void* beta,const void* c,rocblas_datatype ct,rocblas_int ldc,void* d,rocblas_datatype dt,rocblas_int ldd,rocblas_datatype compute,rocblas_gemm_algo algo,int32_t index,uint32_t flags);
rocblas_status rocblas_create_handle(rocblas_handle* h);
rocblas_status rocblas_destroy_handle(rocblas_handle h);
rocblas_status rocblas_get_version_string(char* buf,size_t len);
rocblas_status rocblas_get_pointer_mode(rocblas_handle h,rocblas_pointer_mode* p);
rocblas_status rocblas_get_atomics_mode(rocblas_handle h,rocblas_atomics_mode* p);
rocblas_status rocblas_set_stream(rocblas_handle h,hipStream_t stream);
enum values {rocblas_pointer_mode_host=0,rocblas_atomics_allowed=1,rocblas_operation_transpose=112,rocblas_operation_none=111,rocblas_datatype_f32_r=151,rocblas_gemm_flags_none=0,rocblas_gemm_algo_solution_index=1};'''
        calls=[]
        class Function:
            def __init__(self,name):self.name=name
            def __call__(self,*args):
                calls.append((self.name,args))
                if self.name=='rocblas_create_handle':args[0]._obj.value=123
                if self.name=='rocblas_get_version_string':args[0].value=b'test'
                if self.name=='rocblas_get_pointer_mode':args[1]._obj.value=0
                if self.name=='rocblas_get_atomics_mode':args[1]._obj.value=1
                return 0
        functions={name:Function(name) for name in ('rocblas_create_handle','rocblas_destroy_handle','rocblas_get_version_string','rocblas_get_pointer_mode','rocblas_get_atomics_mode','rocblas_set_stream','rocblas_sgemm','rocblas_gemm_ex')}
        class Tensor:
            device='fake'
            def __init__(self,p):self.p=p
            def data_ptr(self):return self.p
            def expand(self,*args):return self
            def copy_(self,other):return self
        torch=NS(empty=lambda *a,**k:Tensor(33),float32='float32',cuda=NS(current_stream=lambda:NS(cuda_stream=0)))
        with patch('fc_out_perf_native.C.CDLL',return_value=NS(**functions)),patch('fc_out_perf_native.Path.rglob',return_value=[NS(read_text=lambda:header)]):
            pair=NativePair(torch,Tensor(11),Tensor(22),Tensor(44),'test')
            pair.prepare();pair.launch('A');pair.prepare();pair.launch('B');pair.close()
        a=next(args for name,args in calls if name=='rocblas_sgemm');b=next(args for name,args in calls if name=='rocblas_gemm_ex')
        self.assertEqual((a[7].value,a[9].value,a[12].value),(22,11,33))
        self.assertEqual((b[7].value,b[10].value,b[14].value,b[17].value),(22,11,33,33))
        self.assertEqual(b[22],8880)
        self.assertEqual(len(functions['rocblas_sgemm'].argtypes),14)
        self.assertEqual(len(functions['rocblas_gemm_ex'].argtypes),24)


if __name__=='__main__':unittest.main()
