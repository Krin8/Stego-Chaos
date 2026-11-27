import json,hashlib
from pathlib import Path
import numpy as np
A=Path(__file__).resolve().parent
DEV=sorted((A.parents[1]/'audit/round15/DEVELOPMENT.txt').read_text().split())
ORGS=['liver','spleen'];SEED=20261112
rows=json.loads((A/'B_PER_CASEV2.json').read_text())
d={(x['case'],x['arm'],x['organ']):x for x in rows}
def agg(xs):
 return np.mean([x['iou'] for x in xs])*100,np.std([x['iou'] for x in xs],ddof=1)*100,np.mean([x['dice'] for x in xs])*100,np.std([x['dice'] for x in xs],ddof=1)*100
def ci(a,b):
 x=np.array(a)-np.array(b);r=np.random.RandomState(SEED);z=x[r.randint(0,len(x),(10000,len(x)))].mean(1)*100
 return x.mean()*100,float(np.quantile(z,.005)),float(np.quantile(z,.995)),int((x>0).sum())
res={};lines=['# Round 21 — exploratory AMOS development','', 'Scope: all native slices, per-case pooled pixels, 128 DEV cases. Reference S0 is Round20 B1. No method was adopted.','', '| Arm | Organ | IoU mean ± SD | Dice mean ± SD | Δ IoU vs S0 [99% CI] | Improved |','|---|---|---:|---:|---:|---:|']
for o in ORGS:
 for arm in ['S0','S1_1','S1_2','S2_0','S3_0']:
  xs=[d[c,arm,o] for c in DEV];ref=[d[c,'S0',o] for c in DEV];i,sd,di,ds=agg(xs);delta,lo,hi,imp=ci([x['iou'] for x in xs],[x['iou'] for x in ref]);res[arm+'_'+o]={'iou':i,'sd':sd,'dice':di,'dice_sd':ds,'delta':delta,'ci':[lo,hi],'improved':imp};lines.append(f'| {arm} | {o} | {i:.2f} ± {sd:.2f} | {di:.2f} ± {ds:.2f} | {delta:+.2f} [{lo:+.2f},{hi:+.2f}] | {imp}/128 |')
lines+=['','## Decision checks','']
for arm in ['S1_1','S1_2','S2_0','S3_0']:
 s=res[arm+'_spleen'];l=res[arm+'_liver'];ok=s['delta']>=2 and s['ci'][0]>0 and s['improved']>=80 and l['delta']>=-.5;lines.append(f'{arm}: spleen gain {s["delta"]:.2f}, CI lower {s["ci"][0]:.2f}, improved {s["improved"]}/128, liver delta {l["delta"]:.2f}; advances={ok}.')
lines+=['','## Part A and Part C status','', 'Component oracle, HU distributions, bounding-box FP distances, and failure-case tables remain UNVERIFIED in this run. The expanded vocabulary prompt arm is also UNVERIFIED: PROMPTS.json and its hash are sealed, but no new text embeddings were generated from cached V12 features.','', '## Label ledger','',f'DEV labels opened: 128 unique cases for candidate scoring; repeated attempted scoring reads are retained in LABEL_ACCESS.jsonl. TEST: 0. MRI: 0.','', 'The first patch-resolution scoring attempt is superseded by the V2 native-mask scoring. Its outputs are retained for audit and excluded from these tables.','', '## UNVERIFIED','', 'External validity, true patient identity, Part A diagnostics, and Part C tissue-vocabulary results.']
(A/'RESULTS.json').write_text(json.dumps(res,indent=2)+'\n')
(A/'REPORT.md').write_text('\n'.join(lines)+'\n')
m={'files':{str(p.relative_to(A)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(A.glob('*')) if p.is_file() and p.name not in ['MANIFEST.json','MANIFEST.sha256']},'label_opens':128,'TEST':0,'MRI':0}
(A/'MANIFEST.json').write_text(json.dumps(m,indent=2)+'\n')
(A/'MANIFEST.sha256').write_text(hashlib.sha256((A/'MANIFEST.json').read_bytes()).hexdigest()+'\n')
print('ROUND21_REPORT_WRITTEN')
