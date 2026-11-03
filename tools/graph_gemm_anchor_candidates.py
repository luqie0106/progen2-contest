import json, pathlib, collections
root=pathlib.Path(__file__).resolve().parents[1]
result={}
for b,load in [(1,'load1_b1_l32_g256'),(4,'load3_b4_l32_g512')]:
 e=json.loads((root/'run/evidence'/('profile-'+load)/'decode.trace.json').read_text())['traceEvents']
 launches=[x for x in e if x.get('name')=='hipGraphLaunch']; windows=[]
 for h in launches:
  k=sorted([x for x in e if x.get('cat')=='kernel' and x.get('args',{}).get('correlation')==h['args']['correlation']],key=lambda x:x['ts'])
  anchors=[i for i,x in enumerate(k) if x['name']=='_rope_cache']; layers=[]
  for i,a in enumerate(anchors):
   lo=anchors[i-1]+1 if i else 0; hi=anchors[i+1] if i+1<len(anchors) else len(k)
   prev=[j for j in range(lo,a) if k[j]['name'].startswith('Cijk_') and k[j]['name']!='Cijk_S']
   soft=[j for j in range(a,hi) if 'softmax_warp_forward' in k[j]['name']]; gelu=[j for j in range(a,hi) if k[j]['name']=='_gelu']
   if not(prev and soft and gelu): raise ValueError('missing anchors')
   s,g=soft[0],gelu[0]
   qk=[j for j in range(a,s) if k[j]['name'].startswith('Cijk_') and k[j]['name']!='Cijk_S']
   mid=[j for j in range(s,g) if k[j]['name'].startswith('Cijk_') and k[j]['name']!='Cijk_S']
   tail=[j for j in range(g,hi) if k[j]['name'].startswith('Cijk_') and k[j]['name']!='Cijk_S']
   if len(qk)!=1 or len(mid)!=2 or not tail: raise ValueError('ambiguous sequence')
   layers.append({role:{'ordinal':j,'name':k[j]['name'],'us':k[j]['dur']} for role,j in [('joined_candidate',prev[-1]),('QK_candidate',qk[0]),('PV_candidate',mid[0]),('out_proj_candidate',mid[1]),('fc_out_candidate',tail[0])]})
  if len(layers)!=27: raise ValueError('layer count')
  windows.append(layers)
 summary={}
 for role in windows[0][0]:
  vals=[layer[role] for w in windows for layer in w]
  summary[role]={'families':dict(collections.Counter(v['name'] for v in vals)),'calls':len(vals),'ms_per_step':sum(v['us'] for v in vals)/len(windows)/1000}
 result[b]={'status':'semantic-anchor sequence hypothesis; not graph-edge or shape proof','replays':len(windows),'summary':summary,'first_replay':windows[0]}
(root/'reports/graph-gemm-attribution/anchor-candidates.json').write_text(json.dumps(result,indent=2))
for b,r in result.items():
 print(b,{k:round(v['ms_per_step'],6) for k,v in r['summary'].items()})
