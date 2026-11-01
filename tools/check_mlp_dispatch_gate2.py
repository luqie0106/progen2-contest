#!/usr/bin/env python3
"""Dependency-free Gate2 threshold/order/prerequisite checks, not DCU acceptance."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from mlp_dispatch_gate2_common import CONFIG,evaluate
from run_mlp_dispatch_gate2 import prerequisite
from run_mlp_block_dispatch import checkout_identity
from mlp_native_common import ROOT,write,sha
from review_mlp_dispatch_gate2 import review


def rows(a=100.,b=90.):
    return [dict(block=block,variant=variant,wall_us=a if variant=='A' else b,host_enqueue_us=10.)
            for block in range(8) for variant in ('A','B','B','A')]


class Tests(unittest.TestCase):
    def test_decode_requires_stable_net_gain(self):
        self.assertTrue(evaluate('decode',rows())['passed'])
        self.assertFalse(evaluate('decode',rows(b=100.))['passed'])
        self.assertFalse(evaluate('decode',rows(b=100.1))['passed'])
        self.assertTrue(evaluate('prefill',rows(b=100.1))['passed'])

    def test_prefill_one_percent_boundary(self):
        self.assertTrue(evaluate('prefill',rows(b=101.))['passed'])
        self.assertFalse(evaluate('prefill',rows(b=101.0001))['passed'])

    def test_missing_reordered_and_invalid_measurements(self):
        with self.assertRaises(ValueError):evaluate('decode',rows()[:-1])
        bad=rows();bad[0]['variant']='B'
        with self.assertRaises(ValueError):evaluate('decode',bad)
        for value in (float('nan'),float('inf'),0.,-1.):
            for key in ('wall_us','host_enqueue_us'):
                bad=rows();bad[0][key]=value
                with self.assertRaises(ValueError):evaluate('decode',bad)
        with self.assertRaises(ValueError):evaluate('unknown',rows())

    def test_fixed_prior_token_archive_and_frozen_candidate(self):
        identity=checkout_identity()
        with tempfile.TemporaryDirectory() as d:
            prior=prerequisite(Path(d),identity)
            self.assertTrue((prior/'C/outputs.json').is_file())
        changed=copy.deepcopy(identity);changed['sources']['mlp_block_dispatch/core.py']='0'*64
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            prerequisite(Path(d),changed)

    def test_complete_synthetic_audit_and_missing_raw_rejection(self):
        # Synthetic policy fixture exists only in a temporary directory; no DCU claim.
        with tempfile.TemporaryDirectory() as d:
            out=Path(d);identity=dict(checkout_identity(),worktree='');prior=prerequisite(out,identity)
            write(out/'identity.json',identity);write(out/'identity-after.json',identity)
            write(out/'config.json',CONFIG)
            (out/'cases.json').write_bytes((ROOT/'public_test_data/public_cases.json').read_bytes())
            runtime=json.loads((prior/'A/runtime.json').read_text())
            write(out/'model-runtime.json',dict(config=runtime['model_config'],
                  model_source_sha256=runtime['model_source_sha256'],tokenizer_sha256=runtime['tokenizer_sha256'],assets=runtime['assets']))
            for stage in ('before','after'):
                (out/('environment-'+stage+'.json')).write_bytes((prior/'A/environment-before.json').read_bytes())
            write(out/'installation.json',dict(blocks=27,parameter_sharing=True,all_numerical_before_timing=True))
            results=[];numerical=[];routes=[];raw=[]
            for case in json.loads((out/'cases.json').read_text())['loads']:
                for layer in CONFIG['layers']:
                    for phase in ('prefill','decode'):
                        key=f'{case["id"]}:{layer}:{phase}';m=case['batch_size']*(case['prefix_tokens'] if phase=='prefill' else 1)
                        for side in ('A','C'):
                            path='native' if side=='C' and phase=='decode' else 'aten'
                            routes.append(dict(case=key,side=side,paths=[dict(role=r,path=path,M=m) for r in ('fc_in','fc_out')]))
                        for scope in CONFIG['scopes']:
                            checks=dict(passed=True,finite=True,rtol=1e-4,atol=1e-5)
                            numerical.append(dict(case=key,scope=scope,checks={k:([checks]*3 if scope=='block' else checks)
                                  for k in ('cross0','cross1','repeatA','repeatC')}))
                            rr=rows();results.append(dict(case=key,layer=layer,phase=phase,M=m,scope=scope,**evaluate(phase,rr)))
                            raw.extend(dict(case=key,scope=scope,leg=i,**row) for i,row in enumerate(rr))
            write(out/'numerical.json',numerical);write(out/'routes.json',routes);write(out/'gate2-cases.json',results)
            (out/'raw.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in raw))
            write(out/'status.json',dict(verdict='GATE2_PASS',hardware='MEASURED'))
            def manifest():
                write(out/'evidence-sha256.json',{str(p.relative_to(out)):sha(p) for p in out.rglob('*')
                      if p.is_file() and p!=out/'evidence-sha256.json'})
            manifest();self.assertEqual(review(out)['verdict'],'GATE2_PASS')
            (out/'raw.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in raw[:-1]));manifest()
            with self.assertRaises(ValueError):review(out)


if __name__=='__main__':unittest.main()
