import zipfile,json,collections,pathlib,hashlib
root=pathlib.Path(__file__).resolve().parents[1];z=zipfile.ZipFile(r'C:/Users/wl/Desktop/运行结果/graph-gemm-attribution-retry-20261103T005052Z.zip');pre=z.namelist()[0];out={}
for b in [1,4]:
 raw=z.read(pre+f'b{b}/capture-and-one-replay.trace.json');e=json.loads(raw)['traceEvents'];begin=min(x['ts'] for x in e if x.get('name')=='hipStreamBeginCapture');ops={x['args']['External id']:x for x in e if x.get('name') in ['aten::mm','aten::addmm','aten::bmm'] and x['ts']<begin};hosts={x['args']['correlation']:x for x in e if x.get('cat')=='cuda_runtime' and x['ts']<begin and 'correlation' in x.get('args',{})};counts=collections.Counter()
 for k in e:
  if k.get('cat')!='kernel' or k['ts']>=begin:continue
  h=hosts.get(k.get('args',{}).get('correlation'));o=ops.get(h.get('args',{}).get('External id')) if h else None
  if o and o['ts']<=h['ts']<=o['ts']+o['dur']:
   counts[(str(o['args'].get('Input Dims')),k['name'])]+=1
 log=z.read(pre+f'b{b}.rocblas.log').decode();lines=collections.Counter(line for line in log.splitlines() if 'gemm' in line)
 # Keep sample log records and direct links; raw pointer fields are evidence, not node IDs.
 out[b]={'trace_sha256':hashlib.sha256(raw).hexdigest(),'direct_pre_capture_links':[dict(shape=s,kernel=n,calls=c) for (s,n),c in counts.items()],'rocblas_gemm_records':sum(lines.values()),'rocblas_samples':list(lines)[:20],'status':json.loads(z.read(pre+f'b{b}/status.json'))}
(root/'reports/graph-gemm-attribution/new-capture-audit.json').write_text(json.dumps(out,indent=2))
for b,v in out.items():print(b,[(r['shape'],r['kernel'][:65],r['calls']) for r in v['direct_pre_capture_links']])
