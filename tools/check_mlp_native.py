#!/usr/bin/env python3
"""Meaningful CPU-only regressions for gates, replay and numerical reporting."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
from mlp_native_common import ROOT, MS, ROLES, compare, distribution, paired, write
from review_mlp_native import review


def rows(a=100,b=90,blocks=8):
    return [dict(block=i,variant=v,wall_us=(a if v=='A' else b)+i*.01,host_enqueue_us=10)
            for i in range(blocks) for v in ('A','B','B','A')]


class Gates(unittest.TestCase):
    def test_native_build_uses_host_cpp_and_does_not_hipify_vendor_headers(self):
        sys.path.insert(0,str(ROOT))
        from mlp_native.runtime import build_options
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'dtk';cache=Path(d)/'cache'
            (root/'include/thrust').mkdir(parents=True)
            vendor=root/'include/thrust/sentinel.h'
            vendor.write_text('cudaError_t must_not_be_rewritten;\n')
            before={str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()}
            options=build_options(ROOT/'mlp_native/native.cpp',root,cache)
            self.assertEqual(options['extra_include_paths'],[])
            self.assertTrue(options['with_cuda']) # Torch HIP stream/guard linkage.
            self.assertEqual(Path(options['sources'][0]).suffix,'.cpp')
            self.assertIn('-I'+str(root/'include'),options['extra_cflags'])
            self.assertIn('-fno-fast-math',options['extra_cflags'])
            self.assertNotIn('extra_cuda_cflags',options)
            self.assertEqual(Path(options['sources'][0]).read_bytes(),(ROOT/'mlp_native/native.cpp').read_bytes())
            try:
                from torch.utils.hipify import hipify_python
            except ImportError:
                self.skipTest('Torch absent; option checks passed, hipify check needs Torch')
            converted=hipify_python.hipify(project_directory=options['build_directory'],
                output_directory=options['build_directory'],extra_files=options['sources'],
                header_include_dirs=options['extra_include_paths'],is_pytorch_extension=True,
                show_detailed=False,show_progress=False)
            source=Path(converted[options['sources'][0]].hipified_path)
            self.assertEqual(source.suffix,'.cpp')
            self.assertIn('getCurrentHIPStream',source.read_text())
            self.assertNotIn('c10::cuda::',source.read_text())
            self.assertEqual(before,{str(p):p.read_bytes() for p in root.rglob('*') if p.is_file()})
            from torch.utils.cpp_extension import _is_cuda_file
            self.assertFalse(_is_cuda_file(str(source)))

    def test_launch_disables_tunable_before_import_without_mutating_parent(self):
        from mlp_native_environment import launch_environment
        import subprocess
        for original in ({}, {'PYTORCH_TUNABLEOP_ENABLED':'1','PYTORCH_TUNABLEOP_TUNING':'1'},
                         {'PYTORCH_TUNABLEOP_ENABLED':'0'}):
            parent=dict(original,LD_PRELOAD='/preserved/libffi.so',OTHER='preserved')
            before=parent.copy();child=launch_environment(parent)
            self.assertEqual(parent,before)
            self.assertEqual(child['PYTORCH_TUNABLEOP_ENABLED'],'0')
            self.assertEqual(child['PYTORCH_TUNABLEOP_TUNING'],'0')
            self.assertEqual(child['LD_PRELOAD'],parent['LD_PRELOAD'])
            self.assertEqual(child['OTHER'],'preserved')
        # An actual fresh interpreter must see controls before any Torch import.
        env=launch_environment(__import__('os').environ)
        code="import os,json,sys; print(json.dumps([os.environ['PYTORCH_TUNABLEOP_ENABLED'],os.environ['PYTORCH_TUNABLEOP_TUNING'],'torch' in sys.modules]))"
        result=subprocess.check_output([sys.executable,'-c',code],env=env,text=True)
        self.assertEqual(json.loads(result),['0','0',False])

    def test_server_tuning_true_remains_rejected(self):
        from mlp_native_environment import require_runtime
        from types import SimpleNamespace
        torch=SimpleNamespace(version=SimpleNamespace(hip='6.1.25065'),
                              cuda=SimpleNamespace(is_available=lambda:True))
        record=dict(precision={'allow_tf32':False,'matmul_precision':'highest'},
                    tunable={'binding':True,'enabled':False,'tuning':True})
        with self.assertRaisesRegex(RuntimeError,'TunableOp/search disabled'):
            require_runtime(torch,record)

    def test_stable_win_and_regression(self):
        self.assertTrue(paired(rows())['stable_positive'])
        self.assertFalse(paired(rows(90,100))['stable_positive'])
        self.assertFalse(paired(rows(blocks=4))['stable_positive'])

    def test_single_lucky_min_does_not_promote(self):
        raw=rows(100,102);raw[1]['wall_us']=1
        self.assertFalse(paired(raw)['stable_positive'])

    def test_incomplete_and_nonfinite_rejected(self):
        with self.assertRaises(ValueError):paired(rows()[:-1])
        with self.assertRaises(ValueError):distribution([float('nan')])
        with self.assertRaises(ValueError):distribution([0])

    def test_mean_median_and_distribution(self):
        s=distribution([1,2,3,4]);self.assertEqual(s['p50'],2.5)
        self.assertAlmostEqual(s['p90'],3.7)
        self.assertEqual(s['mean'],2.5)

    def test_gate_source_and_hash_changes_refused(self):
        from mlp_native_common import verify_gate,sha
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'proof').write_text('original')
            write(p/'gate2.json',dict(passed=True,plan={},sources={'source':'hash'},
                                    evidence_sha256={'proof':sha(p/'proof')}))
            with patch('mlp_native_common.sources',return_value={'source':'hash'}), patch('mlp_native_common.validate_plan_evidence'):
                self.assertTrue(verify_gate(p)['passed'])
                (p/'proof').write_text('modified')
                with self.assertRaises(ValueError):verify_gate(p)
            with patch('mlp_native_common.sources',return_value={'source':'new'}):
                with self.assertRaises(ValueError):verify_gate(p)

    def test_environment_blocked_report_is_ten_sections(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);identity=dict(commit='x',git_status='',sources={})
            write(p/'manifest.json',dict(identity=identity,identity_after=identity))
            write(p/'screen-state.json',dict(status='failed',phase='environment',error='no HIP'))
            report=review(p)
            self.assertEqual(report['conclusion'],'ENVIRONMENT_BLOCKED')
            self.assertEqual((p/'REPORT.md').read_text().count('## '),10)

    def test_no_gain_not_claimed_before_complete_screen(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);identity=dict(commit='x',git_status='',sources={})
            write(p/'manifest.json',dict(identity=identity,identity_after=identity))
            write(p/'screen-state.json',dict(status='running',phase='gate1'))
            self.assertEqual(review(p)['conclusion'],'ENVIRONMENT_BLOCKED')

    def test_forged_mlp_promotion_refused(self):
        from mlp_native_common import validate_plan_evidence
        plan={r:{str(m):-2 for m in MS} for r in ROLES};plan['fc_in']['1']=123
        operator=dict(role='fc_in',M=1,index=123,correctness_passed=True,
                      correctness=[dict(passed=True)],confirmation_raw=rows())
        workloads=json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
        cases=[]
        for c in workloads:
            for layer in (0,13,26):
                for phase in ('prefill','decode'):
                    m=c['batch_size']*(c['prefix_tokens'] if phase=='prefill' else 1)
                    cases.append(dict(capture=f'{c["id"]}:{layer}:fc_in:{phase}',M=m,
                         changed=m==1,numerical=dict(passed=True),raw=rows(100,90 if m==1 else 100)))
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            write(p/'operator-results.json',[operator])
            write(p/'mlp-results.json',[dict(plan=plan,passed=True,cases=cases)])
            validate_plan_evidence(p,dict(plan=plan))
            cases[1]['raw']=rows(90,100)
            write(p/'mlp-results.json',[dict(plan=plan,passed=True,cases=cases)])
            with self.assertRaises(ValueError):validate_plan_evidence(p,dict(plan=plan))
            cases[1]['raw']=rows();cases[1]['changed']=False
            write(p/'mlp-results.json',[dict(plan=plan,passed=True,cases=cases)])
            with self.assertRaises(ValueError):validate_plan_evidence(p,dict(plan=plan))

    def test_missing_problem_inventory_cannot_claim_no_gain(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);identity=dict(commit='x',git_status='',sources={})
            write(p/'manifest.json',dict(identity=identity,identity_after=identity))
            write(p/'screen-state.json',dict(status='completed'))
            write(p/'gate1.json',dict(passed=False,shortlist={}))
            self.assertEqual(review(p)['conclusion'],'ENVIRONMENT_BLOCKED')

    def test_native_wrapper_keeps_default_module_untouched(self):
        try:import torch
        except ImportError:self.skipTest('Torch absent')
        sys.path.insert(0,str(ROOT))
        from mlp_native.runtime import make_linear
        class Plan:
            def __init__(self,w,b,routes):self.w,self.b,self.routes=w,b,routes
            def forward(self,x):return torch.nn.functional.linear(x,self.w,self.b)
        class FakeNative:LinearPlan=Plan
        original=torch.nn.Linear(3,4).eval(); x=torch.ones(2,1,3)
        native=make_linear(original,{'2':-1},FakeNative)
        self.assertIs(native.weight,original.weight)
        self.assertEqual(native.plan.routes,{2:-1})
        self.assertTrue(torch.equal(native(x),original(x)))
        self.assertNotIn('forward',original.__dict__)

    def test_cpu_tensor_numerics_if_torch_available(self):
        try:import torch
        except ImportError:self.skipTest('Torch absent; run optional CPU tensor check with Torch interpreter')
        r=torch.tensor([0.,1.,-2.],dtype=torch.float32)
        self.assertTrue(compare(torch,r,r.clone())['bitwise_equal'])
        y=r.clone();y[0]=1e-6
        result=compare(torch,r,y)
        self.assertTrue(result['passed']);self.assertFalse(result['bitwise_equal'])
        y[0]=float('nan');self.assertFalse(compare(torch,r,y)['passed'])
        y=r.double();self.assertFalse(compare(torch,r,y)['passed'])


if __name__=='__main__':unittest.main()
