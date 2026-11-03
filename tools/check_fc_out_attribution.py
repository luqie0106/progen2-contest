import zipfile,json,collections,pathlib
root=pathlib.Path(__file__).resolve().parents[1];out=root/'reports/graph-gemm-attribution';prior=json.loads((out/'new-capture-audit.json').read_text());z=zipfile.ZipFile(r'C:/Users/wl/Desktop/运行结果/graph-gemm-attribution-retry-20261103T005052Z.zip');pre=z.namelist()[0];result={}
for b in [1,4]:
 e=json.loads(z.read(pre+f'b{b}/capture-and-one-replay.trace.json'))['traceEvents'];start=min(x['ts'] for x in e if x.get('name')=='hipStreamBeginCapture');mapped={r['kernel'] for r in prior[str(b)]['direct_pre_capture_links']};remaining=collections.Counter(x['name'] for x in e if x.get('cat')=='kernel' and x['ts']<start and x['name'].startswith('Cijk_') and x['name'] not in mapped)
 lines=[line.split(',') for line in z.read(pre+f'b{b}.rocblas.log').decode().splitlines() if line.startswith('rocblas_gemm_ex,')]
 shapes=collections.Counter(tuple(t[1:6]) for t in lines);solutions=collections.Counter(t[-3] for t in lines)
 assert len(remaining)==1 and next(iter(remaining.values()))==81
 assert shapes=={('T','N','1536',str(b),'6144'):189}
 old=json.loads((out/'anchor-candidates.json').read_text())[str(b)]['summary']['fc_out_candidate']['families'];assert set(remaining)==set(old)
 result[b]=dict(rocblas_shape_counts={str(k):v for k,v in shapes.items()},solution_index_counts=dict(solutions),unexplained_pre_capture_matrix_family=dict(remaining),matches_frozen_fc_out_anchor=True,confidence='high by exhaustive operation-set elimination plus source/API shape; not direct node-handle proof')
(out/'fc-out-crosscheck.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
