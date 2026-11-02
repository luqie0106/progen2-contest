#!/usr/bin/env python3
"""Dependency-free policy/evidence tests. Synthetic timings are not DCU evidence."""
from datetime import datetime,timedelta,timezone
from pathlib import Path
import tempfile
import unittest
import argparse
import sys

from mlp_native_common import ROOT,sha,write
from mlp_dispatch_abba_common import CONFIG,TOKEN_SESSION,read,summarize,unpack_gate2
from review_mlp_dispatch_abba import review
from run_mlp_block_dispatch import checkout_identity
from run_mlp_dispatch_tokens import verify_implementation

GATE2_ARCHIVE=ROOT/'data/stability-repeat01.raw-results.tar.gz'


def times(a=10.,c=9.):
    return {str(i):{s:[a if s.startswith('A') else c]*5 for s in CONFIG['order']} for i in range(4)}


class PolicyTests(unittest.TestCase):
    def test_original_conservative_rule(self):
        self.assertEqual(summarize(times())['decision'],'PERFORMANCE_CANDIDATE')
        self.assertEqual(summarize(times(c=10.))['decision'],'NO_MEASURABLE_GAIN')
        r=times();r['0']['C1']=[10.1]*5
        self.assertEqual(summarize(r)['decision'],'INCONCLUSIVE')

    def test_incomplete_and_invalid_timing_rejected(self):
        for value in (float('nan'),float('inf'),0.,-1.):
            r=times();r['0']['C1'][0]=value
            with self.assertRaises(ValueError):summarize(r)
        r=times();r['0']['A2'].pop()
        with self.assertRaises(ValueError):summarize(r)


class EvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp=tempfile.TemporaryDirectory();cls.root=Path(cls.temp.name)
        root=cls.root
        prior=unpack_gate2(GATE2_ARCHIVE,root/'gate2-prerequisite')
        from review_mlp_dispatch_gate2 import review as gate_review
        write(root/'gate2-review.json',gate_review(prior))
        before=dict(checkout_identity(),worktree='')
        for name in ('mlp_dispatch_abba_common','mlp_dispatch_abba_worker','run_mlp_dispatch_abba','review_mlp_dispatch_abba'):
            before['sources']['tools/'+name+'.py']=sha(ROOT/'tools'/(name+'.py'))
        write(root/'identity.json',before);write(root/'identity-after.json',before)
        write(root/'implementation.json',verify_implementation(before));write(root/'config.json',CONFIG)
        (root/'cases.json').write_bytes((prior/'cases.json').read_bytes())
        cases=read(root,'cases.json')['loads']
        write(root/'processes.json',[dict(stage=s,exit_code=0) for s in CONFIG['order']])
        for i,stage in enumerate(CONFIG['order']):
            side=stage[0];folder=root/stage;folder.mkdir()
            token=prior/TOKEN_SESSION/side
            runtime=read(token,'runtime.json');runtime.update(pid=100+i,native_plans=(
                [dict(layer=j,role=r,callable='LinearPlan.forward') for j in range(27) for r in ('fc_in','fc_out')] if side=='C' else []))
            write(folder/'runtime.json',runtime);write(folder/'status.json',dict(status='COMPLETED',side=side))
            for f in ('inputs.json','token-map.json'):(folder/f).write_bytes((token/f).read_bytes())
            for phase in ('before','after'):
                (folder/('environment-'+phase+'.json')).write_bytes((prior/('environment-'+phase+'.json')).read_bytes())
            if side=='C':(folder/'native-runtime.json').write_bytes((prior/'native-runtime.json').read_bytes())
            mapping=read(token,'token-map.json');records=[];loads=[]
            for case in cases:
                for slot in range(9):
                    phase='reference' if slot==0 else 'warmup' if slot<=3 else 'measured'
                    iteration=0 if slot==0 else slot if slot<=3 else slot-3
                    outputs=case['reference_outputs']
                    records.append(dict(load=case['id'],phase=phase,iteration=iteration,outputs=outputs,
                                        token_ids=[[mapping[x] for x in seq] for seq in outputs]))
                samples=[]
                for j in range(5):
                    t=10. if side=='A' else 9.
                    start=datetime(2026,11,1,tzinfo=timezone.utc)
                    total=case['batch_size']*case['new_tokens']
                    samples.append(dict(iteration=j+1,time_s=t,same=total,total=total,exact_match=True,
                                        consistency_rate=1.,pid=100+i,started_utc=start.isoformat(),
                                        finished_utc=(start+timedelta(seconds=t)).isoformat()))
                loads.append(dict(load_id=case['id'],batch_size=case['batch_size'],prefix_tokens=case['prefix_tokens'],
                                  new_tokens=case['new_tokens'],warmups=[{}]*3,runs=samples))
            write(folder/'validated-outputs.json',records)
            raw=folder/'raw/synthetic';raw.mkdir(parents=True)
            env=read(prior,'environment-after.json')
            write(raw/'result.json',dict(status='completed',git_commit=before['head'],git_branch=before['branch'],
                                        warmup_per_load=3,repeat_per_load=5,solution_metadata=runtime['metadata'],
                                        torch=env['torch'],hip=env['hip'],device='BW',
                                        submission=CONFIG['entries'][side],loads=loads))

    @classmethod
    def tearDownClass(cls):cls.temp.cleanup()

    def test_complete_synthetic_evidence(self):
        r=review(self.root,verify_hashes=False)
        self.assertEqual(r['errors'],[])
        self.assertEqual(r['decision'],'PERFORMANCE_CANDIDATE')
        self.assertEqual((r['same'],r['total']),(92160,92160))
        self.assertEqual((r['A_C_same'],r['A_C_total']),(46080,46080))

    def test_saved_success_flags_cannot_hide_token_change(self):
        path=self.root/'C1/validated-outputs.json';old=path.read_bytes()
        try:
            rows=read(path.parent,path.name);row=rows[4]
            mapping=read(self.root/'C1','token-map.json')
            replacement=next(x for x in mapping if x!=row['outputs'][0][-1])
            row['outputs'][0]=row['outputs'][0][:-1]+replacement
            row['token_ids'][0][-1]=mapping[replacement]
            write(path,rows)
            r=review(self.root,verify_hashes=False)
            self.assertEqual(r['decision'],'NUMERICAL_FAILURE')
            self.assertIsNotNone(r['first_difference'])
        finally:path.write_bytes(old)

    def test_missing_measurement_is_inconclusive(self):
        path=self.root/'C2/raw/synthetic/result.json';old=path.read_bytes()
        try:
            r=read(path.parent,path.name);r['loads'][-1]['runs'].pop();write(path,r)
            self.assertEqual(review(self.root,verify_hashes=False)['decision'],'INCONCLUSIVE')
        finally:path.write_bytes(old)

    def test_partial_numerical_failure_stops_without_replacement(self):
        path=self.root/'processes.json';status=self.root/'C1/status.json'
        old=path.read_bytes();old_status=status.read_bytes()
        try:
            write(path,[dict(stage='A1',exit_code=0),dict(stage='C1',exit_code=1)])
            write(status,dict(status='NUMERICAL_FAILURE',side='C',error='saved actual output mismatch'))
            r=review(self.root,verify_hashes=False)
            self.assertEqual(r['decision'],'NUMERICAL_FAILURE')
        finally:path.write_bytes(old);status.write_bytes(old_status)

    def test_manifest_coverage_and_hash(self):
        root=self.root
        write(root/'evidence-sha256.json',{str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file() and p!=root/'evidence-sha256.json'})
        self.assertEqual(review(root)['decision'],'PERFORMANCE_CANDIDATE')
        path=root/'C2/status.json';old=path.read_bytes()
        try:
            path.write_text('{}')
            r=review(root)
            self.assertEqual(r['decision'],'INCONCLUSIVE')
            self.assertTrue(any('Evidence hash mismatch' in e for e in r['errors']))
        finally:path.write_bytes(old)


if __name__=='__main__':
    parser=argparse.ArgumentParser(add_help=False)
    parser.add_argument('--gate2-archive',type=Path,default=GATE2_ARCHIVE)
    args,remaining=parser.parse_known_args()
    GATE2_ARCHIVE=args.gate2_archive.resolve()
    unittest.main(argv=[sys.argv[0],*remaining])
