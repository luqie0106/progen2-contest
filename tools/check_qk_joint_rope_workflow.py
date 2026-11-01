#!/usr/bin/env python3
"""Synthetic artifact rejection tests, not HIP or performance evidence."""
import copy
from datetime import datetime,timedelta,timezone
import json
from pathlib import Path
import tempfile
import unittest
from review_qk_joint_rope import launches,benchmark

ROOT=Path(__file__).resolve().parents[1]


def write(p,v):
    p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(v))


def fixtures(run):
    write(run/'manifest.json',dict(git_commit='synthetic',git_branch='feat/qk-joint-rope'))
    for load in ('B1','B8'):
        for side,n,symbol in [('A',432,'_rotary_kernel'),('B',216,'_qk_joint_rotary_kernel')]:
            f=run/f'profile-{side}-{load}';meta={'joint':side=='B'}
            write(f/'runtime.json',dict(entry='qkv_fp32_optimized'if side=='A'else 'qk_joint_rope',metadata=meta))
            total=8 if load=='B1'else 64
            write(f/'raw/run/metadata.json',dict(status='completed',options=dict(profile_tokens=8,module_scopes=False),
                solution_metadata=meta,loads=[dict(same=total,total=total,unprofiled_consistency=dict(same=total))]))
            events=[]
            for i in range(n):
                events.extend([dict(ph='X',cat='cuda_runtime',name='hipModuleLaunchKernel',args=dict(correlation=i)),
                    dict(ph='X',cat='kernel',name=symbol,dur=2,args=dict(correlation=i))])
            events.append(dict(ph='X',cat='kernel',name='unchanged-gemm',dur=50,args=dict(correlation=9999)))
            write(f/'raw/run/load.trace.json',dict(traceEvents=events))
    cases=json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
    for index,stage in enumerate(('A1','B1','B2','A2')):
        pid=100+index;meta={'joint':stage.startswith('B')}
        write(run/stage/'runtime.json',dict(entry='qk_joint_rope'if stage.startswith('B')else 'qkv_fp32_optimized',
            metadata=meta,pid=pid,torch='synthetic',hip='synthetic'))
        result=dict(status='completed',git_commit='synthetic',git_branch='feat/qk-joint-rope',
                    warmup_per_load=3,repeat_per_load=5,solution_metadata=meta,
                    torch='synthetic',hip='synthetic',device='synthetic',loads=[])
        generated=[]
        for case in cases:
            seconds=.9 if stage.startswith('B')else 1.
            samples=[]
            for i in range(5):
                start=datetime(2026,11,1,tzinfo=timezone.utc)+timedelta(seconds=i*2)
                total=case['batch_size']*case['new_tokens']
                samples.append(dict(time_s=seconds,same=total,total=total,exact_match=True,pid=pid,
                    started_utc=start.isoformat(),finished_utc=(start+timedelta(seconds=seconds)).isoformat()))
            result['loads'].append(dict(load_id=case['id'],batch_size=case['batch_size'],
                prefix_tokens=case['prefix_tokens'],new_tokens=case['new_tokens'],warmups=[{}]*3,runs=samples))
            generated.extend([dict(prefixes=case['prefixes'],tokens=case['new_tokens'],outputs=case['reference_outputs'])]*8)
        write(run/stage/'raw/run/result.json',result);write(run/stage/'generated.json',generated)


class Checks(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.run=Path(self.tmp.name);fixtures(self.run)
    def tearDown(self):self.tmp.cleanup()
    def mutate(self,path,fn):
        p=self.run/path;j=json.loads(p.read_text());fn(j);write(p,j)
    def test_accept_expected_launches(self):
        r=launches(self.run);self.assertEqual(r['B8']['B']['rope_unique_launches'],216)
    def test_reject_extra_copy(self):
        self.mutate('profile-B-B1/raw/run/load.trace.json',lambda j:j['traceEvents'].append(dict(ph='X',cat='gpu_memcpy',name='extra',dur=1)))
        with self.assertRaises(AssertionError):launches(self.run)
    def test_reject_duplicate_runtime(self):
        self.mutate('profile-B-B8/raw/run/load.trace.json',lambda j:j['traceEvents'].append(copy.deepcopy(j['traceEvents'][0])))
        with self.assertRaises(AssertionError):launches(self.run)
    def test_reject_missing_launch(self):
        self.mutate('profile-B-B8/raw/run/load.trace.json',lambda j:j['traceEvents'].pop(1))
        with self.assertRaises(AssertionError):launches(self.run)
    def test_reject_profile_token_failure(self):
        self.mutate('profile-B-B8/raw/run/metadata.json',lambda j:j['loads'][0].update(same=63))
        with self.assertRaises(AssertionError):launches(self.run)
    def test_candidate_rule(self):self.assertEqual(benchmark(self.run)['decision'],'PERFORMANCE_CANDIDATE')
    def test_reject_failed_benchmark(self):
        self.mutate('B1/raw/run/result.json',lambda j:j.update(status='failed'))
        with self.assertRaises(AssertionError):benchmark(self.run)
    def test_reject_false_token_claim(self):
        def change(j):j[3]['outputs']=['wrong']
        self.mutate('B2/generated.json',change)
        with self.assertRaises(AssertionError):benchmark(self.run)
    def test_reject_wrong_workload(self):
        self.mutate('A2/raw/run/result.json',lambda j:j['loads'][0].update(batch_size=2))
        with self.assertRaises(AssertionError):benchmark(self.run)
    def test_reject_wrong_environment(self):
        self.mutate('A1/raw/run/result.json',lambda j:j.update(hip='other'))
        with self.assertRaises(AssertionError):benchmark(self.run)


if __name__=='__main__':unittest.main()
