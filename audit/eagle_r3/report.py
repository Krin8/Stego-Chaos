from pathlib import Path
import hashlib,json
import numpy as np
p=Path(__file__).resolve().parent;root=p.parents[1]
def load(q):return json.loads(q.read_text())
def sha(q):
    with q.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def put(n,v):(p/n).write_text(json.dumps(v,indent=2,allow_nan=False))
res=load(p/'metrics.json');seal=load(p/'prediction_seal.json')
pts=sorted(res['F1']['patients'],key=int)
draw=np.random.default_rng(20261102).integers(len(pts),size=(10000,len(pts)))
def compare(a,b):
    dif=np.array([np.array(res[a]['patients'][pt][:2])-res[b]['patients'][pt][:2] for pt in pts]);return dict(mean=dif.mean(0).tolist(),ci=np.percentile(dif[draw].mean(1),[.5,99.5],axis=0).T.tolist(),improved=(dif>0).sum(0).tolist(),patients=dict(zip(pts,dif.tolist())))
controls=[k for k in res if k.startswith('D')]
pairs=[('W3_16',k) for k in controls+['F1','W2_16','W1_16']]+[('W2_16','W1_16'),('W1_16','N1_0.995')]
comp={a+' minus '+b:compare(a,b) for a,b in pairs};put('paired.json',comp)
selected=[max((k for k in controls if k.startswith(arm)),key=lambda k:(res[k]['mean'][0],float(k.split('_')[1])*(1 if arm=='D2' else -1))) for arm in ['D1','D2','D3']]
best=max(selected,key=lambda k:res[k]['mean'][0]);r=comp['W3_16 minus '+best]
outcome=('Mask expansion explains the gain under the declared rule.' if r['mean'][0]<1 else 'The graph adds beyond expansion under the declared rule.' if r['ci'][0][0]>0 else 'The attribution is inconclusive.')
stats=[json.loads(l) for l in (root/'audit/eagle_r2b/train_rows.jsonl').read_text().splitlines()]
assert len(stats)==len(seal['rows'])
bands={}
for arm in ['W1','W2','W3']:
 for rad in [6,10,16]:
    k=f'{arm}_{rad}';total=kept=0
    for row in stats:
        n=seal['rows'][str(row['index'])]['band'][str(rad)];f=row['stats'][k]['unseeded_pixels'];assert 0<=f<=n;total+=n;kept+=f
    bands[k]=[total,total-kept,kept]
put('bands.json',bands)
lines=['# Gate R3 | CT refinement attribution','','**'+outcome+'**',f"Best control {best}, {res[best]['mean'][0]:.3f}% liver IoU. W3_16 minus this control {r['mean'][0]:+.3f} points (paired 99% CI {r['ci'][0][0]:+.3f} to {r['ci'][0][1]:+.3f}). Selected controls: "+', '.join(selected)+'.','','For the component test:']
for k in ['W2_16','W3_16']:
    v=compare(k,'W1_16');supported=v['mean'][0]>=.5 and v['ci'][0][0]>0
    lines.append(f"- {k} vs W1_16: {v['mean'][0]:+.3f} points. "+('Incremental benefit meets the criterion.' if supported else 'No added value by the declared threshold.'))
lines+=['','## Native refinements scored at 224 across 16 training patients','','| Setting | Patient-pooled liver IoU ± sample SD (%) | Dice ± SD (%) | FP boundary / interior | FN boundary / interior |','|---|---:|---:|---:|---:|']
for k,v in res.items():
    fb,fi,nb,ni=v['errors'];m=v['mean'];s=v['sd'];lines.append(f"| {k} | {m[0]:.3f} ± {s[0]:.3f} | {m[1]:.3f} ± {s[1]:.3f} | {fb:,} / {fi:,} | {nb:,} / {ni:,} |")
lines+=['','## Paired patient effects (points)','','| Comparison | Δ IoU [99% CI] | Patients improved | Δ Dice [99% CI] | Patients improved |','|---|---:|---:|---:|---:|']
for k,v in comp.items():
    m=v['mean'];c=v['ci'];n=v['improved'];lines.append(f"|{k}|{m[0]:+.3f} [{c[0][0]:+.3f}, {c[0][1]:+.3f}]|{n[0]}/16|{m[1]:+.3f} [{c[1][0]:+.3f}, {c[1][1]:+.3f}]|{n[1]}/16|")
lines+=['','All individual paired deltas: [paired.json](paired.json).','', '## Native band assignment','','| Setting | Band pixels | Seed-connected pixels (%) | M0 fallback pixels (%) |','|---|---:|---:|---:|']
for k,(n,c,f) in bands.items():lines.append(f"|{k}|{n:,}|{c:,} ({100*c/n:.2f}%)|{f:,} ({100*f/n:.2f}%)|")
lines+=['','The band was reconstructed from saved native soft fields and the deterministic disk seeds. Fallback counts came from the sealed per-slice solver statistics. Seed-connected includes one-class components assigned analytically. The number requiring a direct linear solve is UNVERIFIED.','','## Five worst slices per setting','', 'Manifest row IDs with per-slice liver IoU (%), ascending; ties by row ID. Full sample IDs and counts in [metrics.json](metrics.json).']
for k,v in res.items():lines.append('- '+k+' — '+', '.join(f"{r['index']} ({r['iou']:.2f})" for r in v['worst']))
lines+=['','## Label ledger and limits','','Prediction label reads: zero. Scoring: one header and 1,869 train rows, once per slice for all methods after seal verification. Validation reads: zero. See [row ledger](train_label_reads.jsonl). Results and control selection use the same training cohort. External validity, held-out control superiority, and causal generalization from this attribution rule remain UNVERIFIED.']
put('decision.json',dict(outcome=outcome,selected=selected,best=best,paired=r))
manifest={q.name:sha(q) for q in sorted(p.iterdir()) if q.is_file() and q.name not in ['REPORT.md','manifest.json','MANIFEST.sha256','suite.log','status.json']}
put('manifest.json',manifest);lines+=['','Evidence manifest SHA-256: '+sha(p/'manifest.json')]
(p/'REPORT.md').write_text('\n'.join(lines)+'\n')
(p/'MANIFEST.sha256').write_text(sha(p/'manifest.json')+'  manifest.json\n'+sha(p/'REPORT.md')+'  REPORT.md\n')

