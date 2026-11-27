"""Report only measured outputs; incomplete stages remain explicitly unverified."""
import json,hashlib,datetime
from pathlib import Path
import numpy as np
A=Path(__file__).resolve().parent;ROOT=A.parents[1];S=Path.home()/'stego_scratch/round22'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
dev=sorted((ROOT/'audit/round15/DEVELOPMENT.txt').read_text().split())
lines=['# Round 22 — exploratory AMOS DEVELOPMENT','', 'Label-free methods with label-assisted development choices. Earlier artifacts are unchanged. Round21 S1–S3 results are INVALID and are not evidence about the hypotheses. No pipeline is adopted or frozen.','', '## Static diagnosis','', (A/'DIAGNOSIS.md').read_text(),'', '## Part A: all native slices','',(A/'PART_A.md').read_text()]
results={};unverified=['External validity and true patient independence.','The inherited Round19 calibration used DEV labels; subsequent cross-fold comparisons do not erase that development history.']
for name in ['PARITY','CORE_PARITY']:
 p=A/(name+'_SUMMARY.json');stop=A/(name+'_STOP.json');folder=A/('parity_cases' if name=='PARITY' else 'core_parity_cases')
 if p.exists():lines+=['',f'{name}: '+p.read_text().strip()]
 elif stop.exists():lines+=['',f'**STOP — {name} failed:** '+stop.read_text().strip()]
 else:lines+=['',f'{name}: incomplete, {len(list(folder.glob("*.json")))} case receipts.'];unverified.append(name+' completion')
for part in ['B','C']:
 p=A/(part+'_PER_CASE.json');scope='all native slices' if part=='B' else 'every-third native slices; largest 3D component on sampled volume'
 lines+=['',f'## Part {part} — {scope}','']
 if not p.exists():
  lines+=['Not completed. No outcome or advancement claim is made.'];unverified.append('Part '+part+' results')
  timing=A/('PART_B_TIMING.json' if part=='B' else 'PART_C_TIMING.json')
  if timing.exists():lines+=['', 'Timing gate: `'+timing.read_text().strip()+'`']
  continue
 rows=json.loads(p.read_text());lookup={(r['case'],r['arm'],r['organ']):r for r in rows};arms=sorted({r['arm'] for r in rows});stats={};foldrows=[]
 lines+=['| Arm | Organ | IoU mean ± sample SD (%) | Dice mean ± sample SD (%) | Δ vs B1 [99% CI] (points) | Improved | Empty-slice FP | Outside-z FP |','|---|---|---:|---:|---:|---:|---:|---:|']
 for arm in arms:
  for org in ['liver','spleen']:
   xs=[lookup[c,arm,org] for c in dev];ys=[lookup[c,'S0',org] for c in dev];iv=np.array([x['iou'] for x in xs]);dv=np.array([x['dice'] for x in xs]);delta=iv-np.array([y['iou'] for y in ys]);rng=np.random.RandomState(20261112);boot=delta[rng.randint(0,len(delta),(10000,len(delta)))].mean(1)*100;ci=np.quantile(boot,[.005,.995]).tolist()
   s=dict(iou=float(iv.mean()*100),iou_sd=float(iv.std(ddof=1)*100),dice=float(dv.mean()*100),dice_sd=float(dv.std(ddof=1)*100),delta=float(delta.mean()*100),ci99=ci,improved=int((delta>0).sum()),empty_FP_pixels=sum(x['empty_FP_pixels'] for x in xs),outside_z_FP=sum(x['outside_z_FP'] for x in xs),empty_slices_with_FP=sum(x['empty_slices_with_FP'] for x in xs),empty_GT_slices=sum(x['empty_GT_slices'] for x in xs));stats[arm+'_'+org]=s
   lines.append(f"| {arm} | {org} | {s['iou']:.3f} ± {s['iou_sd']:.3f} | {s['dice']:.3f} ± {s['dice_sd']:.3f} | {s['delta']:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}] | {s['improved']}/128 | {s['empty_FP_pixels']} | {s['outside_z_FP']} |")
   for fold in sorted({x['fold'] for x in xs}):
    z=[x for x in xs if x['fold']==fold];foldrows.append(dict(arm=arm,organ=org,fold=fold,n=len(z),iou=float(np.mean([x['iou'] for x in z])*100),dice=float(np.mean([x['dice'] for x in z])*100)))
 decisions={}
 for arm in arms:
  if arm=='S0':continue
  s=stats[arm+'_spleen'];l=stats[arm+'_liver'];ok=s['delta']>=2 and s['ci99'][0]>0 and s['improved']>=80 and l['delta']>=-.5;decisions[arm]=ok
  lines+=['',f"{arm}: advances = **{ok}** (spleen gain {s['delta']:+.3f}, CI lower {s['ci99'][0]:+.3f}, improved {s['improved']}/128; liver gain {l['delta']:+.3f})."]
 selections=json.loads((A/(part+'_SELECTIONS.json')).read_text());lines+=['', 'Selection and edge flags are in `'+part+'_SELECTIONS.json`; every candidate’s scores are in `'+part+'_case_metrics/`. No grid was extended.','', '| Arm | Organ | Fold | n | IoU (%) | Dice (%) |','|---|---|---:|---:|---:|---:|']
 for x in foldrows:lines.append(f"| {x['arm']} | {x['organ']} | {x['fold']} | {x['n']} | {x['iou']:.3f} | {x['dice']:.3f} |")
 results[part]=dict(scope=scope,summary=stats,folds=foldrows,decisions=decisions,selections=selections)
 # Null comparisons must reproduce independently computed Part A B1 values for all-slice scope.
 if part=='B':
  for c in dev:
   pa=json.loads((A/'part_a_cases'/(c+'.json')).read_text())
   for o in ['liver','spleen']:assert lookup[c,'S0',o]['iou']==pa['organs'][o]['B1_iou'],('null score mismatch',c,o)
  lines+=['','Null sanity: S0/B1 per-case IoU matches the independent Part A calculation exactly for all 128 cases and both organs. S0 minus itself is 0 in every fold and bootstrap comparison.']
ledger=[json.loads(l) for l in (A/'LABEL_ACCESS.jsonl').read_text().splitlines() if l];assert all(r['case'] in dev and r.get('TEST')==0 and r.get('MRI')==0 for r in ledger)
by={}
for r in ledger:by[r['purpose']]=by.get(r['purpose'],0)+1
label=dict(raw_DEV_label_member_opens=len(ledger),unique_DEV_cases=len({r['case'] for r in ledger}),by_purpose=by,TEST_label_opens=0,TEST_features=0,MRI_opens=0,image_only_prediction_stage_label_opens=0)
lines+=['','## Label-use ledger','',json.dumps(label,indent=2),'','Every open is recorded in LABEL_ACCESS.jsonl. DEV labels are used for diagnostics, scoring and outer-training calibration only.','', '## UNVERIFIED','']+['- '+s for s in unverified]
(A/'RESULTS.json').write_text(json.dumps(results,indent=2)+'\n');(A/'LABEL_USE_LEDGER.json').write_text(json.dumps(label,indent=2)+'\n');(A/'REPORT.md').write_text('\n'.join(lines)+'\n')
files={str(p.relative_to(A)):sha(p) for p in sorted(A.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name not in ['MANIFEST.json','MANIFEST.sha256','FINAL_SEAL_VERIFICATION.json','REPORT_MANIFEST_LINK.md'] and not p.name.endswith('.log')}
manifest=dict(files=files,generated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),label_use=label,reference_R19='0133a13c210dc8e8c4834fd7cd196f23a78fc8f7f8df6d0ef2013cd61411ad58',reference_R20='974d274a42d3b2e69039ac72d6c76131101ac9a48af91d893d2f9f7ba250ef72',logs_excluded_as_append_only=True,UNVERIFIED=unverified)
(A/'MANIFEST.json').write_text(json.dumps(manifest,indent=2)+'\n');h=sha(A/'MANIFEST.json');(A/'MANIFEST.sha256').write_text(h+'\n')
for p,v in files.items():assert sha(A/p)==v
(A/'FINAL_SEAL_VERIFICATION.json').write_text(json.dumps(dict(manifest_sha256=h,files_verified=len(files),all_match=True),indent=2)+'\n');(A/'REPORT_MANIFEST_LINK.md').write_text('REPORT.md is hash-bound in MANIFEST.json. Manifest SHA-256: '+h+'\n');print('REPORT_SEALED',h,flush=True)
