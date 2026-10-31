"""Local negative route checks and CPU wrapper checks; never run HIP inference."""
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from fc_out_model_check import ModelScope, PHASES, REPLAYS, TARGET, review, selected
from check_fc_out_scope import FakeTunable

try:
    import torch
except ImportError:
    torch=None


class RouteChecks(unittest.TestCase):
    def fixture(self,all_fc_out=False):
        paths=[TARGET,'transformer.h.1.mlp.fc_out'];calls=[]
        targets=paths if all_fc_out else [TARGET]
        for phase in PHASES:
            for step in range(8):
                for path in paths:
                    shape=[8,32 if step==0 else 1,6144]
                    bootstrap=phase=='reference' and path==TARGET and step==1
                    fixed=selected(phase,path,shape,targets)
                    calls.append(dict(phase=phase,module_path=path,input_shape=shape,
                        selected=fixed,bootstrap_default=bootstrap,enabled_before=False,
                        enabled_after=False,enabled_during=fixed or bootstrap,
                        a='0x10' if path==TARGET else '0x20',b=hex(100+len(calls)),c=hex(1000+len(calls))))
        for phase in REPLAYS:
            fixed=selected(phase,TARGET,[8,1,6144])
            calls.append(dict(phase=phase,module_path=TARGET,input_shape=[8,1,6144],selected=fixed,
                              enabled_before=False,enabled_after=False,enabled_during=fixed,a='0x10',b='0x999',c=hex(1000+len(calls))))
        linears=paths+['transformer.h.0.mlp.fc_in']
        r=dict(probe_exit_code=0,fc_out_paths=paths,fc_out_calls=calls,linear_paths=linears,
               all_fc_out=all_fc_out,target_paths=targets,
               linear_entry_counts={path:44 if path==TARGET else 40 for path in linears},
               linear_exit_counts={path:44 if path==TARGET else 40 for path in linears},
               restored_state=dict(enabled=False,tuning=False,forward_restored=True))
        rows=[]
        for x in calls:
            if x['input_shape']!=[8,1,6144]:continue
            if x['selected']:
                row=['rocblas_gemm_ex','T','N','1536','8','6144','1',x['a'],'f32_r','6144',x['b'],'f32_r','6144','1',x['c'],'f32_r','1536',x['c'],'f32_r','1536','f32_r','1','8880','none','atomics_allowed']
            else:
                row=['rocblas_sgemm','T','N','1536','8','6144','1',x['a'],'6144',x['b'],'6144','1',x['c'],'1536','atomics_allowed']
            rows.append(row)
        return r,rows

    def run_review(self,r,rows):
        with tempfile.TemporaryDirectory() as d:
            run=Path(d);(run/'check').mkdir();(run/'check/result.json').write_text(json.dumps(r))
            (run/'rocblas-trace.log').write_text('\n'.join(','.join(x) for x in rows)+'\n')
            with contextlib.redirect_stdout(io.StringIO()):rc=review(run)
            return rc,json.loads((run/'route_review.json').read_text())

    def test_valid_route(self):
        r,rows=self.fixture();rc,result=self.run_review(r,rows)
        self.assertEqual(rc,0);self.assertEqual(result['selected_requests'],16)
        self.assertEqual(result['numerical_acceptance'],'not_assessed')

    def test_all_layer_route(self):
        r,rows=self.fixture(all_fc_out=True);rc,result=self.run_review(r,rows)
        self.assertEqual(rc,0);self.assertEqual(result['selected_requests'],30)
        self.assertEqual(result['selected_module_count'],2)

    def test_partial_target_set_rejected_in_all_layer_mode(self):
        r,rows=self.fixture(all_fc_out=True);r['target_paths']=[TARGET]
        self.assertEqual(self.run_review(r,rows)[0],1)

    def test_second_layer_default_route_rejected(self):
        r,rows=self.fixture(all_fc_out=True)
        row=next(x for x in rows if x[0]=='rocblas_gemm_ex' and x[7]=='0x20')
        row[:]=['rocblas_sgemm','T','N','1536','8','6144','1',row[7],'6144',row[10],'6144','1',row[14],'1536','atomics_allowed']
        self.assertEqual(self.run_review(r,rows)[0],1)

    def test_peer_pointer_swap_rejected(self):
        r,rows=self.fixture();next(x for x in rows if x[0]=='rocblas_gemm_ex')[7]='0x20'
        self.assertEqual(self.run_review(r,rows)[0],1)

    def test_unexpected_fixed_prefill_rejected(self):
        r,rows=self.fixture();extra=list(next(x for x in rows if x[0]=='rocblas_gemm_ex'));extra[4]='256';rows.append(extra)
        self.assertEqual(self.run_review(r,rows)[0],1)

    def test_missing_linear_coverage_rejected(self):
        r,rows=self.fixture();r['linear_exit_counts'][r['linear_paths'][-1]]-=1
        self.assertEqual(self.run_review(r,rows)[0],1)

    def test_replay_input_change_rejected(self):
        r,rows=self.fixture();r['fc_out_calls'][-1]['b']='0xdead';rows[-1][10]='0xdead'
        self.assertEqual(self.run_review(r,rows)[0],1)

    def test_unrestored_forward_rejected(self):
        r,rows=self.fixture();r['restored_state']['forward_restored']=False
        self.assertEqual(self.run_review(r,rows)[0],1)

    @unittest.skipIf(torch is None,'CPU Torch required for actual Module wrapper check')
    def test_actual_module_scope_and_cleanup(self):
        self.check_actual_module_scope(False)

    @unittest.skipIf(torch is None,'CPU Torch required for actual Module wrapper check')
    def test_actual_all_module_scope_and_cleanup(self):
        self.check_actual_module_scope(True)

    def check_actual_module_scope(self,all_fc_out):
        class ProGenMLP(torch.nn.Module):
            def __init__(self):
                super().__init__();self.fc_out=torch.nn.Linear(6144,1536,device='meta')
                self.fc_out.weight=torch.nn.Parameter(torch.zeros((1536,6144)),requires_grad=False)
                self.fc_out.bias=torch.nn.Parameter(torch.zeros(1536),requires_grad=False)
        model=torch.nn.Module();model.transformer=torch.nn.Module();block=torch.nn.Module();block.mlp=ProGenMLP()
        second=torch.nn.Module();second.mlp=ProGenMLP()
        model.transformer.h=torch.nn.ModuleList([block,second])
        model.peer=torch.nn.Linear(6144,1536,device='meta')
        state=FakeTunable();report={'fc_out_calls':[]};scope=ModelScope(torch,state,model,report,all_fc_out=all_fc_out);scope.install()
        seen=[]
        def linear(x,weight,*args):
            seen.append((state.is_enabled(),weight.data_ptr()));return x.new_zeros((*x.shape[:-1],1536))
        try:
            with patch('torch.nn.functional.linear',side_effect=linear):
                scope.phase='reference';scope.target(torch.zeros(8,1,6144))
                scope.phase='candidate_free';scope.target(torch.zeros(8,32,6144));scope.target(torch.zeros(8,1,6144))
                second.mlp.fc_out(torch.zeros(8,32,6144));second.mlp.fc_out(torch.zeros(8,1,6144))
                model.peer(torch.zeros(8,1,6144))
            first=scope.target.weight.data_ptr();other=second.mlp.fc_out.weight.data_ptr()
            self.assertNotEqual(first,other)
            self.assertEqual(seen,[(True,first),(False,first),(True,first),(False,other),
                                   (all_fc_out,other),(False,model.peer.weight.data_ptr())])
            self.assertFalse(state.is_enabled())
            with patch('torch.nn.functional.linear',side_effect=RuntimeError('linear failed')):
                with self.assertRaisesRegex(RuntimeError,'linear failed'):
                    (second.mlp.fc_out if all_fc_out else scope.target)(torch.zeros(8,1,6144))
            self.assertFalse(state.is_enabled())
        finally:scope.close()
        self.assertNotIn('forward',scope.target.__dict__)
        self.assertFalse(scope.target._forward_hooks);self.assertFalse(scope.target._forward_pre_hooks)
        self.assertNotIn('forward',second.mlp.fc_out.__dict__)
        self.assertFalse(second.mlp.fc_out._forward_hooks);self.assertFalse(second.mlp.fc_out._forward_pre_hooks)


if __name__=='__main__':unittest.main()
