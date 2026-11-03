import tarfile,json,pathlib,hashlib
root=pathlib.Path(__file__).resolve().parents[1]
p=pathlib.Path(r'C:/Users/wl/Desktop/运行结果/capture.IUOXOjWi.tar.gz'); rows=[]
with tarfile.open(p) as t:
 for m in t:
  if '/trace/isolated_' not in m.name or not m.name.endswith('.json'): continue
  raw=t.extractfile(m).read(); e=json.loads(raw).get('traceEvents',[])
  ops=[x for x in e if x.get('name')=='aten::mm' and x.get('args',{}).get('Input Dims') in ([[1,1536],[1536,1536]],[[4,1536],[1536,1536]])]
  if not ops: continue
  op=ops[0]; oid=op['args']['External id']; hosts={x['args']['correlation']:x for x in e if x.get('cat')=='cuda_runtime' and 'correlation' in x.get('args',{})}
  ks=[]
  for k in e:
   if k.get('cat')!='kernel': continue
   h=hosts.get(k.get('args',{}).get('correlation'))
   ks.append({'name':k['name'],'kernel_correlation':k.get('args',{}).get('correlation'),'host':h,'matches_mm_external_id':bool(h and h.get('args',{}).get('External id')==oid)})
  rows.append({'member':m.name,'sha256':hashlib.sha256(raw).hexdigest(),'mm':op,'kernels':ks})
(root/'reports/graph-gemm-attribution/isolated-out-proj-evidence.json').write_text(json.dumps(rows,indent=2))
print('isolated same-shape traces',len(rows),'direct mm-linked kernels',sum(k['matches_mm_external_id'] for r in rows for k in r['kernels']))
