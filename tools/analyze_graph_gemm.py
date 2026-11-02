import json, collections, pathlib, csv, hashlib
root=pathlib.Path(__file__).resolve().parents[1]
out=root/'reports/graph-gemm-attribution'; out.mkdir(parents=True,exist_ok=True)
audit={}; rows=[]
for b,c,load in [(1,288,'load1_b1_l32_g256'),(4,544,'load3_b4_l32_g512')]:
 p=root/'run/evidence'/('profile-'+load)
 events=json.loads((p/'decode.trace.json').read_text())['traceEvents']
 hosts={e.get('args',{}).get('correlation'):e['name'] for e in events if e.get('cat')=='cuda_runtime'}
 kernels=[e for e in events if e.get('cat')=='kernel']
 counts=collections.Counter(); durations=collections.Counter(); links=collections.Counter()
 for e in kernels:
  counts[e['name']]+=1; durations[e['name']]+=e['dur']; links[hosts.get(e.get('args',{}).get('correlation'),'NO_HOST_MATCH')]+=1
 audit[str(b)]={'trace_sha256':hashlib.sha256((p/'decode.trace.json').read_bytes()).hexdigest(), 'flow_phases':dict(collections.Counter(e.get('ph') for e in events if e.get('cat')=='ac2g')), 'cpu_op_names':dict(collections.Counter(e.get('name') for e in events if e.get('cat')=='cpu_op')), 'categories':dict(collections.Counter(e.get('cat','none') for e in events)), 'kernel_host_links':dict(links),'host_names':dict(collections.Counter(hosts.values())), 'kernel_arg_keys':sorted(set(k for e in kernels for k in e.get('args',{}))), 'top_kernels':[{'name':n,'calls':counts[n],'us_per_step':t/16} for n,t in durations.most_common(12)]}
 for name,m,n,k,batch,weight in [('joined',b,10752,1536,1,True),('fc_out',b,1536,6144,1,True),('out_proj',b,1536,1536,1,True),('QK',1,c,96,b*16,False),('PV',1,96,c,b*16,False),('lm_head',b,32,1536,1,True)]:
  f=2*m*n*k*batch; w=4*n*k*batch if weight else 0; traffic=4*(m*k+k*n+m*n)*batch
  rows.append(dict(B=b,C=c,node=name,M=m,N=n,K=k,batch=batch,FLOPs=f,weight_bytes=w,input_output_bytes=traffic-w,total_bytes=traffic,AI=f/traffic))
(out/'trace-audit.json').write_text(json.dumps(audit,indent=2))
with (out/'shapes.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(json.dumps({b:{k:v for k,v in a.items() if k!='top_kernels'} for b,a in audit.items()},indent=2))
print('\n'.join(str(r) for r in rows))
