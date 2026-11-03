import argparse, hashlib, io, json, math, statistics, subprocess, tarfile
from pathlib import Path
import torch
torch.set_num_threads(1)
parser=argparse.ArgumentParser(description='Offline verification of saved BW GEMM evidence; no inference')
parser.add_argument('archive',type=Path)
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args()
repo=Path(__file__).resolve().parents[1]
package=args.archive
cases=json.loads((repo/'public_test_data/public_cases.json').read_text())['loads']
report={'scope':'Independent CPU offline audit of saved real BW evidence; no new hardware run','package_sha256':hashlib.sha256(package.read_bytes()).hexdigest()}
def digest(b): return hashlib.sha256(b).hexdigest()
with tarfile.open(package) as outer:
    blobs={m.name:outer.extractfile(m).read() for m in outer if m.isfile()}
    assert set(blobs)=={'graph-gemm-20261102T225037.tar','graph-gemm-b1-20261102T230851.tar'}
    assert digest(blobs['graph-gemm-20261102T225037.tar'])=='8870a6702387cc25f7104946530b9cceb5e467921ebf4871aa03dc5794a128f2'
    for name,blob in blobs.items():
        root=name[:-4]
        with tarfile.open(fileobj=io.BytesIO(blob)) as t:
            def data(n): return t.extractfile(root+'/'+n).read()
            def read(n): return json.loads(data(n))
            identity=read('identity.json')
            source_count=0
            for path,expected in identity['sources'].items():
                code=subprocess.check_output(['git','-C',str(repo),'show',identity['commit']+':'+path])
                assert digest(code)==expected, path
                source_count+=1
            compiled_count=0
            for m in t:
                if m.isfile() and m.name.endswith('-compiled.json'):
                    compiled=json.loads(t.extractfile(m).read())
                    parent=m.name.rsplit('/',1)[0]
                    for artifact in compiled['artifacts'].values():
                        assert digest(t.extractfile(parent+'/'+artifact['path']).read())==artifact['sha256']
                        compiled_count+=1
            if name.startswith('graph-gemm-2026'):
                rows=read('kernel/numerical.json')
                expected={(c['id'],off,layer) for c in cases if c['batch_size']!=8 for off in (0,c['new_tokens']//2-1,c['new_tokens']-2) for layer in range(27)}
                assert len(rows)==243 and {(r['load'],r['offset'],r['layer']) for r in rows}==expected
                checks=0
                max_abs=0
                for row in rows:
                    raw=data('kernel/'+row['raw'])
                    assert digest(raw)==row['sha256']
                    tensors=torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True)
                    assert len(tensors['reference'])==len(tensors['actual'])==2
                    for ref,actual in zip(tensors['reference'],tensors['actual']):
                        ref,actual=ref.view(torch.float32),actual.view(torch.float32)
                        assert ref.shape==actual.shape and torch.isfinite(ref).all() and torch.isfinite(actual).all()
                        assert torch.allclose(ref,actual,rtol=1e-4,atol=1e-5)
                        max_abs=max(max_abs,float((ref-actual).abs().max()))
                        checks+=1
                samples=read('kernel/kernel-samples.json')
                assert len(samples)==40 and {(r['M'],r['leg'],r['sample']) for r in samples}=={(m,l,i) for m in (1,4) for l in ('A1','B1','B2','A2') for i in range(5)}
                timings=[]
                for m in (1,4):
                    a=[r['us_per_projection'] for r in samples if r['M']==m and r['leg'].startswith('A')]
                    b=[r['us_per_projection'] for r in samples if r['M']==m and r['leg'].startswith('B')]
                    assert all(math.isfinite(x) and x>0 for x in a+b)
                    timings.append(dict(M=m,control_us=statistics.mean(a),candidate_us=statistics.mean(b),reduction_percent=100*(1-statistics.mean(b)/statistics.mean(a))))
                report['local']={'sha':identity['commit'],'sources_verified':source_count,'compiled_artifacts_verified':compiled_count,'real_inputs':len(rows),'numerical_checks_passed':checks,'max_abs_error':max_abs,'timings':timings,'decision':read('review.json')['decision']}
            else:
                assert read('b1-reuse.json')['archive_sha256']==digest(blobs['graph-gemm-20261102T225037.tar'])
                times={}; tokens=0; requests_count=0
                for side in ('A','B'):
                    assert read(side+'-exit.json')['exit_code']==0
                    assert read(side+'/status.json')['passed']
                    assert read(side+'/identity.json')==identity
                    assert read(side+'/runtime.json')['extension_sha256']=='a1efe2f9bf7a8b08f41728a42755b5c0d4a00d94d11fe1303050de4d5bd52b10'
                    routes=read(side+'/capture-routes.json')
                    assert [(r['batch'],r['capacity']) for r in routes]==[(1,288),(8,288),(4,544),(4,576)]
                    for r in routes:
                        specialized=side=='B' and r['batch']==1
                        assert r['calls']==dict(specialized=108 if specialized else 0,control=0 if specialized else 108)
                    req=read(side+'/requests.json')
                    result_names=[n for n in t.getnames() if n.startswith(root+'/'+side+'/benchmark/') and n.endswith('/result.json')]
                    assert len(result_names)==1
                    result=json.loads(t.extractfile(result_names[0]).read())
                    assert result['status']=='completed' and result['repeat_per_load']==2
                    times[side]={}
                    for case in cases:
                        requests=[r for r in req if r['load']==case['id']]
                        assert len(requests)==2
                        for r in requests:
                            assert r['outputs']==case['reference_outputs']
                            d=r['diagnostics'];g=case['new_tokens'];l=case['prefix_tokens']
                            assert d['graph_present'] and d['mode']=='graph' and d['all_kv_fp32']
                            assert d['counter']==g and d['position']==l+g-1 and d['visible']==l+g-1 and d['replay_calls']==g-1 and d['capacity']==l+g
                            requests_count+=1;tokens+=case['batch_size']*g
                        for field in ('capture_count','graph_object_id','kv_pointers'):
                            assert requests[0]['diagnostics'][field]==requests[1]['diagnostics'][field]
                        load=next(r for r in result['loads'] if r['load_id']==case['id'])
                        assert len(load['runs'])==2 and all(r['exact_match'] and r['same']==r['total'] and r['time_s']>0 for r in load['runs'])
                        times[side][case['id']]=[r['time_s'] for r in load['runs']]
                rows=[]
                for case in cases:
                    load=case['id'];aa=statistics.mean(times['A'][load]);bb=statistics.mean(times['B'][load])
                    rows.append(dict(load=load,control_s=aa,candidate_s=bb,reduction_percent=100*(1-bb/aa)))
                assert max(r['reduction_percent'] for r in rows)>=2 and min(r['reduction_percent'] for r in rows)<0
                assert read('review.json')['decision']=='NO_GAIN'
                report['full_model']={'sha':identity['commit'],'sources_verified':source_count,'compiled_artifacts_verified':compiled_count,'requests_verified':requests_count,'token_positions_verified':tokens,'capture_routing':'PASS','measured_graph_storage_stability':'PASS','loads':rows,'decision':'NO_GAIN'}
args.output.write_text(json.dumps(report,indent=2))
print(json.dumps(report,indent=2))
