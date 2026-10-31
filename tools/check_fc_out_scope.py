"""Local scope/negative-log checks; no HIP inference or performance claims."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

from fc_out_tunable_check import review, scoped_linear_call


class FakeTunable:
    def __init__(self):self.enabled=False
    def is_enabled(self):return self.enabled
    def tuning_is_enabled(self):return False
    def enable(self,value):self.enabled=value


class ScopeChecks(unittest.TestCase):
    def test_operation_and_exception_restore(self):
        tunable=FakeTunable();entry={}
        self.assertTrue(scoped_linear_call(tunable,tunable.is_enabled,entry))
        self.assertFalse(tunable.is_enabled())
        with self.assertRaisesRegex(RuntimeError,'operation failed'):
            def fail():
                self.assertTrue(tunable.is_enabled())
                raise RuntimeError('operation failed')
            scoped_linear_call(tunable,fail,entry)
        self.assertFalse(tunable.is_enabled())
        self.assertIs(entry['enabled_after'],False)

    def test_preexisting_enabled_state_rejected(self):
        tunable=FakeTunable();tunable.enable(True)
        with self.assertRaisesRegex(ValueError,'disabled route/search'):
            scoped_linear_call(tunable,lambda:self.fail('must not execute'),{})
        self.assertTrue(tunable.is_enabled())

    def fixture(self):
        labels=['reference','tunable_default','peer_before_candidate','tunable_candidate',
                'peer_between_candidates','tunable_candidate_repeat','peer_after_exception','restored_default']
        enabled=[False,True,False,True,False,True,False,False]
        params=dict(transA='T',transB='N',m=1536,n=8,k=6144,lda=6144,ldb=6144,ldc=1536,alpha=1.,beta=1.)
        r=dict(probe_exit_code=0,module_isolation_probe=True,observed_problem=params,
               solution_requested=8880,input_addresses=dict(weight='0x10',x='0x20'),tuning=False,
               calls=[dict(label=label,output_address='0x30',enabled_before=False,enabled_during=on,
                           enabled_after=False,module_path='probe.fc_out' if on else 'probe.same_shape_peer')
                      for label,on in zip(labels,enabled)],comparisons={'reference':{'finite':True}},
               injected_exception=dict(caught='InjectedScopeError',enabled_before=False,enabled_during=True,enabled_after=False))
        s='rocblas_sgemm,T,N,1536,8,6144,1,0x10,6144,0x20,6144,1,0x30,1536,atomics_allowed'
        g='rocblas_gemm_ex,T,N,1536,8,6144,1,0x10,f32_r,6144,0x20,f32_r,6144,1,0x30,f32_r,1536,0x30,f32_r,1536,f32_r,1,8880,none,atomics_allowed'
        return r,[g if label in ('tunable_candidate','tunable_candidate_repeat') else s for label in labels]

    def run_review(self,r,rows):
        with tempfile.TemporaryDirectory() as temporary:
            run=Path(temporary);(run/'check').mkdir()
            (run/'check/result.json').write_text(json.dumps(r))
            (run/'rocblas-trace.log').write_text('\n'.join(rows)+'\n')
            with contextlib.redirect_stdout(io.StringIO()):rc=review(run)
            return rc,json.loads((run/'route_review.json').read_text())

    def test_valid_scope_and_legacy_routes(self):
        r,rows=self.fixture();rc,result=self.run_review(r,rows)
        self.assertEqual(rc,0)
        self.assertEqual(result['serial_same_shape_peer_isolation'],'confirmed_at_API_level')
        self.assertIsNone(result['full_model_isolation'])
        r=copy.deepcopy(r);r.pop('module_isolation_probe')
        keep=[0,1,3,5,7];r['calls']=[r['calls'][i] for i in keep]
        self.assertEqual(self.run_review(r,[rows[i] for i in keep])[0],0)

    def test_peer_fixed_request_rejected(self):
        r,rows=self.fixture();rows[4]=rows[3]
        self.assertEqual(self.run_review(r,rows)[0],1)

    def test_missing_native_call_rejected(self):
        r,rows=self.fixture();rows.pop()
        self.assertEqual(self.run_review(r,rows)[0],1)

    def test_exception_leak_rejected(self):
        r,rows=self.fixture();r['injected_exception']['enabled_after']=True
        self.assertEqual(self.run_review(r,rows)[0],1)

    def test_module_label_mismatch_rejected(self):
        r,rows=self.fixture();r['calls'][3]['module_path']='probe.same_shape_peer'
        self.assertEqual(self.run_review(r,rows)[0],1)


if __name__=='__main__':unittest.main()
