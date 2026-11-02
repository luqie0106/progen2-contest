#!/usr/bin/env python3
"""CPU-only contract tests; never simulate DCU acceptance."""
import ast
import copy
import importlib.util
from pathlib import Path
import sys
import tempfile
import types
import unittest
from graph_ablation_common import ROOT,BASE,CONFIG,VARIANTS,ORDER,classify
from mlp_native_common import git

class Contracts(unittest.TestCase):
    def test_protected_sources(self):
        allowed=('graph_ablation/','tools/graph_ablation','tools/run_graph_ablation.py','tools/review_graph_ablation.py','tools/check_graph_ablation.py','docs/analysis/graph-ablation-revival/')
        self.assertTrue(all(n.startswith(allowed) for n in git('diff','--name-only',BASE,'--').splitlines()))

    def test_compile_actual_step_transformations(self):
        # Execute only dependency-free make_step against the real inherited source.
        inherited=ROOT/'full_step_graph/solution.py'
        tree=ast.parse(inherited.read_text())
        cls=next(n for n in tree.body if isinstance(n,ast.ClassDef))
        step=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_step')
        namespace={};exec(compile(ast.fix_missing_locations(ast.Module(body=[step],type_ignores=[])),str(inherited),'exec'),namespace)
        # inspect needs the actual file definition, so provide a tiny source accessor.
        source='\n'.join(inherited.read_text().splitlines()[step.lineno-1:step.end_lineno])
        module=ast.parse((ROOT/'graph_ablation/solution.py').read_text())
        make=next(n for n in module.body if isinstance(n,ast.FunctionDef) and n.name=='make_step')
        env=dict(Integrated=types.SimpleNamespace(_step=namespace['_step']),ast=ast,
                 textwrap=__import__('textwrap'),inspect=types.SimpleNamespace(getsource=lambda _:source))
        exec(compile(ast.Module(body=[make],type_ignores=[]),'test-transform','exec'),env)
        control=env['make_step']('control')
        self.assertEqual(control.__code__.co_code,namespace['_step'].__code__.co_code)
        for variant in VARIANTS:
            function=env['make_step'](variant)
            names=set(function.__code__.co_names)
            self.assertIn('_original_qkv' if variant=='no_grouped_qkv' else 'qkv_proj',names)
            self.assertEqual('_double_add' in names,variant=='revive_double_add')
            if variant not in ('no_grouped_qkv','revive_double_add'):
                self.assertEqual(function.__code__.co_code,control.__code__.co_code)

    def test_statistical_directions_and_noise(self):
        a=[2,2.01,2.02,2.01,2]
        b=[1.8,1.81,1.82,1.81,1.8]
        rows=dict(A1=a,A2=a,B1=b,B2=b)
        self.assertEqual(classify(rows)['decision'],'REMOVE_BETTER')
        self.assertEqual(classify(rows,True)['decision'],'REVIVAL_PERFORMANCE_CANDIDATE')
        self.assertEqual(classify(dict(A1=b,A2=b,B1=a,B2=a))['decision'],'KEEP_BETTER')
        self.assertEqual(classify(dict(A1=a,A2=a,B1=a,B2=a))['decision'],'INCONCLUSIVE')
        rows['B2']=[1.8,1.81,1.82,1.81,2.03]
        self.assertEqual(classify(rows)['decision'],'INCONCLUSIVE')
        for bad in ([1]*4,[1,1,float('nan'),1,1],[1,1,0,1,1]):
            with self.assertRaises(ValueError):classify(dict(A1=a,A2=a,B1=b,B2=bad))

    def test_compact_preserves_body(self):
        expected=(ROOT/'attention_rope_layout/kernel.py').read_text().split('\ndef launch_rotary')[0]
        expected=expected.replace('_rotary_kernel','_compact_rotary_kernel').replace('+ rotary * sin_rotary_stride','+ (rotary // 2) * sin_rotary_stride').replace('+ rotary * cos_rotary_stride','+ (rotary // 2) * cos_rotary_stride')
        self.assertEqual((ROOT/'graph_ablation/compact_kernel.py').read_text(),expected.rstrip()+'\n')

    def test_residual_exact_port(self):
        import subprocess
        source=subprocess.check_output(['git','show','b56a5b12725e204a4efb24374ebbe45728d1badc:residual_add_experiment/kernel.py'],cwd=ROOT)
        self.assertEqual((ROOT/'graph_ablation/residual.py').read_bytes(),source)

    def test_offline_evidence_recomputation_and_failures(self):
        import json
        from mlp_native_common import write,sha
        from full_step_graph_common import lifecycle
        from review_graph_ablation import review
        cases=json.loads((ROOT/'public_test_data/public_cases.json').read_text())['loads']
        def diag(batch,length,tokens,capture):
            return dict(request=dict(batch=batch,prefix=length,generated=tokens),mode='graph',
                capacity=length+tokens,replay_calls=tokens-1,counter=tokens,
                position=length+tokens-1,visible=length+tokens-1,all_kv_fp32=True,
                graph_present=True,capture_count=capture,kv_pointers=[capture*100+i for i in range(54)])
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);v='no_native_mlp'
            ident=dict(head='fixture-only',branch='fixture-only',status='',sources={})
            write(root/'identity.json',ident);write(root/'identity-after.json',ident)
            write(root/'config.json',dict(policy=CONFIG,phase='screen',variants=[v]))
            write(root/'cases.json',dict(loads=cases));write(root/'status.json',{v:dict(status='COMPLETED')})
            write(root/'processes.json',[dict(name=n,exit_code=0) for n in ('tokens-control','tokens-'+v,v+'-A1',v+'-B1')])
            for name in ('tokens-control','tokens-'+v,v+'-A1',v+'-B1'):
                out=root/name;out.mkdir()
                variant='control' if name in ('tokens-control',v+'-A1') else v
                write(out/'identity.json',ident)
                write(out/'runtime.json',dict(variant=variant,max_positions=2048,native={},assets={},tokenizer_sha256='fixture',model_source_sha256='fixture'))
                write(out/'environment-before.json',dict(env={}))
                write(out/'environment-after.json',dict(env={}))
                if name.startswith('tokens-'):
                    write(out/'outputs.json',[dict(load=c['id'],outputs=c['reference_outputs'],
                        diagnostics=diag(c['batch_size'],c['prefix_tokens'],c['new_tokens'],i+1)) for i,c in enumerate(cases)])
                    extra=[]
                    for q,capture in zip(lifecycle(cases),(5,5,5,6,7)):
                        extra.append(dict(request=q,outputs=['A'*8]*q['batch'],diagnostics=diag(q['batch'],q['length'],8,capture)))
                    write(out/'lifecycle.json',extra)
                    from graph_ablation_evidence import write_bits
                    tensor=dict(dtype='float32',shape=[1],stride=[1],storage_offset=0,device='synthetic-only',bits=[0])
                    operators=[]
                    for b in (1,4,8):
                        for pos in (0,31,287,575,2047):
                            for mode in ('eager','graph'):
                                proof=write_bits(out,'rope-B%d-P%d-%s'%(b,pos,mode),dict(kind='rope',batch=b,position=pos,mode=mode),
                                    {k:tensor for k in ('query','key','reference_sin','reference_cos','decode_sin','decode_cos')},[tensor,tensor],[tensor,tensor])
                                operators.append(dict(batch=b,position=pos,mode=mode,graph_bitwise=True,**proof))
                    write(out/'operator-gate.json',operators)
                else:
                    records=[];loads=[]
                    for i,c in enumerate(cases[:2]):
                        for slot in range(9):
                            row=dict(load=c['id'],phase='reference' if slot==0 else 'warmup' if slot<=3 else 'measured',outputs=c['reference_outputs'])
                            if slot:row['diagnostics']=diag(c['batch_size'],c['prefix_tokens'],c['new_tokens'],i+1)
                            records.append(row)
                        loads.append(dict(load_id=c['id'],warmups=[{}]*3,runs=[dict(time_s=2 if variant=='control' else 1.8,
                            same=c['batch_size']*c['new_tokens'],total=c['batch_size']*c['new_tokens']) for _ in range(5)]))
                    write(out/'outputs.json',records)
                    raw=out/'raw'/'fixture';raw.mkdir(parents=True)
                    write(raw/'result.json',dict(status='completed',git_commit=ident['head'],warmup_per_load=3,repeat_per_load=5,loads=loads))
            def manifest():
                write(root/'evidence-sha256.json',{str(p.relative_to(root)):sha(p) for p in root.rglob('*') if p.is_file() and p!=root/'evidence-sha256.json'})
            manifest()
            result=review(root)
            self.assertTrue(all(r['decision']=='INCONCLUSIVE' and r['reduction_percent']>9 for r in result['variants'][v]['loads'].values()))
            # Raw successful numerical data is mandatory; booleans cannot bypass it.
            op_path=root/('tokens-'+v)/'operator-gate.json';op_saved=op_path.read_text()
            operators=json.loads(op_saved)
            bad_sets=[
                [dict(r,mode='eager') for r in operators],
                [dict(r,position=r['position']+2) for r in operators],
                [operators[0]]+operators[:-1],operators[:-1],operators+[operators[0]],
                [operators[1],operators[0]]+operators[2:]]
            for bad in bad_sets:
                write(op_path,bad);manifest()
                with self.assertRaisesRegex(ValueError,'coverage'):review(root)
            op_path.write_text(op_saved)
            raw_path=op_path.parent/operators[0]['evidence'];raw_saved=raw_path.read_text()
            raw=json.loads(raw_saved);raw['actual'][0]['bits']=[-2147483648]
            write(raw_path,raw)
            operators[0]['evidence_sha256']=sha(raw_path);write(op_path,operators);manifest()
            with self.assertRaisesRegex(ValueError,'independently recomputed raw bits'):review(root)
            raw_path.write_text(raw_saved);op_path.write_text(op_saved)
            raw_path.unlink();manifest()
            with self.assertRaisesRegex(ValueError,'Missing or changed raw'):review(root)
            raw_path.write_text(raw_saved);manifest()
            path=root/(v+'-B1')/'outputs.json';saved=path.read_text();rows=json.loads(saved)
            rows[4]['outputs'][0]='A'*256;write(path,rows)
            with self.assertRaisesRegex(ValueError,'manifest'):review(root)
            manifest()
            with self.assertRaisesRegex(ValueError,'NUMERICAL_FAILURE'):review(root)
            path.write_text(saved);rows=json.loads(saved)
            rows[4]['diagnostics']['capture_count']+=1;write(path,rows);manifest()
            with self.assertRaisesRegex(ValueError,'recapture'):review(root)
            path.write_text(saved);manifest()
            process=json.loads((root/'processes.json').read_text());process[1],process[2]=process[2],process[1]
            write(root/'processes.json',process);manifest()
            with self.assertRaisesRegex(ValueError,'before all'):review(root)

    def test_add_raw_bits_recomputed_and_bound(self):
        import json
        from mlp_native_common import write,sha
        from graph_ablation_evidence import write_bits,verify_case
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)
            write(out/'runtime.json',dict(variant='revive_double_add'))
            write(out/'identity.json',dict(head='synthetic-only'))
            t=dict(dtype='float32',shape=[2],stride=[1],storage_offset=0,device='synthetic-only',bits=[-2147483648,2143289345])
            for name,case in (('double-add-B1',dict(kind='double-add',batch=1)),
                              ('real-add-load1-L0',dict(kind='real-add',load='load1',layer=0))):
                row=dict(bitwise=True,**write_bits(out,name,case,dict(a=t,m=t,x=t),[t],[t]))
                verify_case(out,row,name,case,('a','m','x'),1)
                path=out/row['evidence'];saved=path.read_text()
                raw=json.loads(saved);raw['actual'][0]['bits'][1]+=1
                write(path,raw);row['evidence_sha256']=sha(path)
                with self.assertRaisesRegex(ValueError,'independently recomputed raw bits'):
                    verify_case(out,row,name,case,('a','m','x'),1)
                path.write_text(saved);row['evidence_sha256']=sha(path)
                write(out/'identity.json',dict(head='changed'))
                with self.assertRaisesRegex(ValueError,'source/case binding'):
                    verify_case(out,row,name,case,('a','m','x'),1)
                write(out/'identity.json',dict(head='synthetic-only'))
                with self.assertRaisesRegex(ValueError,'Incomplete raw'):
                    verify_case(out,row,name,case,('a','m','x','missing'),1)

    def test_final_review_failure_returns_nonzero(self):
        import contextlib,io,json
        from unittest.mock import patch
        import run_graph_ablation as runner
        import review_graph_ablation as reviewer
        with tempfile.TemporaryDirectory() as d:
            out=Path(d)/'session'
            with patch.object(sys,'argv',['run_graph_ablation.py','--out',str(out),'--variant','no_native_mlp']), \
                 patch.object(runner,'identity',return_value=dict(head='synthetic-only',status='',sources={})), \
                 patch.object(runner,'preflight'), \
                 patch.object(runner.subprocess,'run',return_value=types.SimpleNamespace(returncode=0)), \
                 patch.object(reviewer,'gate'),patch.object(reviewer,'environment_key',return_value={}), \
                 patch.object(reviewer,'review',side_effect=ValueError('Source/environment/assets mismatch')), \
                 contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(runner.main(),1)
            report=json.loads((out/'report.json').read_text())
            self.assertEqual(report['decision'],'INCONCLUSIVE')
            self.assertIn('Source/environment/assets mismatch',report['error'])
            self.assertEqual(json.loads((out/'status.json').read_text())['no_native_mlp']['status'],'COMPLETED')
            self.assertTrue((out/'evidence-sha256.json').is_file())

    def test_python_syntax(self):
        files=list((ROOT/'graph_ablation').glob('*.py'))+list((ROOT/'tools').glob('*graph_ablation*.py'))
        for path in files:compile(path.read_text(),str(path),'exec')

if __name__=='__main__':unittest.main()
