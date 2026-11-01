#!/usr/bin/env python3
"""Dependency-free policy/evidence tests; synthetic data is never hardware proof."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from mlp_dispatch_tokens_common import compare_tokens, validate_cases, verify_routes, SEED, WORKLOADS, ENTRIES
from mlp_native_common import sha, write
from review_mlp_dispatch_tokens import review


def cases():
    return [dict(id=f'load{i}',batch_size=b,prefix_tokens=p,new_tokens=g,
                 prefixes=['A'*p]*b,reference_outputs=['A'*g]*b)
            for i,(b,p,g) in enumerate(WORKLOADS)]


def routes(case,side):
    return [dict(layer=layer,phase=phase,role=role,path=path,
                 M=case['batch_size']*(case['prefix_tokens'] if phase=='prefill' else 1),calls=calls)
            for layer in range(27) for role in ('fc_in','fc_out')
            for phase,path,calls in [('prefill','aten',1),('decode','native' if side=='C' else 'aten',case['new_tokens']-1)]]


class Tests(unittest.TestCase):
    def test_exact_and_last_token_difference(self):
        case=cases()[2];a=[[1]*512 for _ in range(4)];c=copy.deepcopy(a);c[3][511]=2
        row=compare_tokens(case,a,c)
        self.assertEqual((row['same'],row['total']),(2047,2048))
        self.assertEqual((row['first_difference']['sample'],row['first_difference']['position']),(3,511))
        with self.assertRaises(ValueError):compare_tokens(case,a,[x[:-1] for x in c])

    def test_no_silent_fallback_or_missing_layers(self):
        for case in cases():
            for side in ('A','C'):verify_routes(case,side,routes(case,side))
        rows=routes(cases()[0],'C');rows[1]['path']='aten'
        with self.assertRaises(ValueError):verify_routes(cases()[0],'C',rows)
        with self.assertRaises(ValueError):verify_routes(cases()[0],'C',routes(cases()[0],'C')[:-1])
        altered=cases();altered[0]['new_tokens']=8
        with self.assertRaises(ValueError):validate_cases(altered)

    def fixture(self,root):
        cc=cases();write(root/'cases.json',dict(loads=cc))
        identity=dict(branch='feat/mlp-block-dispatch',head='synthetic',worktree='',
                      sources={'public_test_data/public_cases.json':sha(root/'cases.json')})
        write(root/'identity.json',identity);write(root/'identity-after.json',identity)
        write(root/'implementation.json',dict(matches_frozen_implementation=True))
        runtime=dict(model_config={},model_source_sha256='x',tokenizer_sha256='x',assets={'weight':'x'},
                     parameter_schema=[],attention_code=['x']*27,deterministic_algorithms=False,
                     generate_code='x',reset_code='x',seed=SEED,decode='greedy',parameter_count=1)
        env=dict(precision={'allow_tf32':False,'matmul_precision':'highest'},
                 tunable={'enabled':False,'tuning':False},torch='2.4.1',hip='6.1',arch='gfx936',device='fake',
                 blas_preference='default',torch_git='x',torch_config='x',dtk_root='x',dtk_version_files={},loaded_libraries=[])
        alphabet='ACDEFGHIKLMNPQRSTVWY'
        for side in ('A','C'):
            out=root/side;out.mkdir()
            write(out/'runtime.json',dict(runtime,entry=ENTRIES[side],
                  metadata={'mlp_block_dispatch':27} if side=='C' else {}))
            for stage in ('before','after'):write(out/('environment-'+stage+'.json'),env)
            write(out/'token-map.json',{x:i for i,x in enumerate(alphabet)})
            write(out/'inputs.json',[dict(load=c['id'],prefixes=c['prefixes'],
                  encoded_prefixes=[[0]*c['prefix_tokens'] for _ in c['prefixes']],
                  max_new_tokens=c['new_tokens'],seed=SEED) for c in cc])
            write(out/'outputs.json',[dict(load=c['id'],outputs=c['reference_outputs'],
                                          token_ids=[[0]*c['new_tokens'] for _ in c['prefixes']]) for c in cc])
            write(out/'routes.json',[dict(load=c['id'],rows=routes(c,side),outputs=c['reference_outputs']) for c in cc])
            write(out/'status.json',dict(status='COMPLETED'))

    def test_pass_and_incomplete_evidence(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root)
            report=review(root,False)
            self.assertEqual(report['verdict'],'TOKEN_PASS');self.assertEqual(report['same'],4608)
            self.assertTrue(report['allow_gate2'])
            (root/'C/routes.json').unlink()
            self.assertEqual(review(root,False)['verdict'],'INCONCLUSIVE')

    def test_failure_is_not_waived_by_other_evidence_errors(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root)
            path=root/'C/outputs.json';rows=json.loads(path.read_text())
            rows[0]['outputs'][0]='C'+rows[0]['outputs'][0][1:];rows[0]['token_ids'][0][0]=1;write(path,rows)
            report=review(root,False)
            self.assertEqual(report['verdict'],'TOKEN_FAILURE');self.assertFalse(report['allow_gate2'])
            self.assertEqual(report['first_difference']['A_letter'],'A')

    def test_hash_and_identity_changes_are_inconclusive(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);self.fixture(root)
            write(root/'evidence-sha256.json',{str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file()})
            self.assertEqual(review(root)['verdict'],'TOKEN_PASS')
            write(root/'identity-after.json',{})
            self.assertEqual(review(root)['verdict'],'INCONCLUSIVE')


if __name__=='__main__':unittest.main()
