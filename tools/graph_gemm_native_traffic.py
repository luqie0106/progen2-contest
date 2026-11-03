from pathlib import Path
import csv
root=Path(__file__).resolve().parents[1];p=root/'reports/graph-gemm-attribution'
rows=list(csv.DictReader((p/'shapes.csv').open()))
for r in rows:
 extra=8*int(r['B'])*1536+6144 if r['node']=='fc_out' else 0
 r['native_extra_bytes']=extra;r['native_min_bytes']=int(r['total_bytes'])+extra;r['native_AI']=int(r['FLOPs'])/r['native_min_bytes']
with (p/'native-traffic.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
