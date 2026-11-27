from pathlib import Path
import json,hashlib,csv,datetime,shutil
import numpy as np
R=Path('/Users/navneetbavineni/Library/CloudStorage/GoogleDrive-navneetbavineni@gmail.com/My Drive/STEGO');A=R/'audit/round17';S=Path.home()/'stego_scratch/round17';Y=S/'targets'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def dump(p,x):p.write_text(json.dumps(x,indent=2)+'\n')
def metric(c):
 t,p,n=c;return t/(t+p+n) if t+p+n else 1.,2*t/(2*t+p+n) if 2*t+p+n else 1.
dev=sorted((R/'audit/round15/DEVELOPMENT.txt').read_text().split());baseline={};gran={'base':[],'roi':[]}
for c in dev:
 d=json.loads((Y/(c+'.json')).read_text());baseline[c]={o:metric(v) for o,v in d['baseline_counts'].items()}
 for k in gran:gran[k]+=d['granularity'][k]
results={};per=[];foldrows=[];fail=[]
for p in sorted((A/'readouts').glob('*.json')):
 d=json.loads(p.read_text());arm=d['arm']
 if d['status']!='complete':fail.append(d);continue
 results.setdefault(arm,{}).update(d['patients'])
 vals=list(d['patients'].values());foldrows.append(dict(arm=arm,fold=d['fold'],n=len(vals),iou=100*np.mean([v['iou'] for v in vals]),dice=100*np.mean([v['dice'] for v in vals]),threshold=d.get('threshold'),subset=d.get('subset')))
summary={};rng=np.random.RandomState(20261112);boot=rng.randint(0,len(dev),(10000,len(dev)))
for arm,patients in results.items():
 assert set(patients)==set(dev),arm
 io=np.array([patients[c]['iou'] for c in dev])*100;di=np.array([patients[c]['dice'] for c in dev])*100;b=np.array([baseline[c]['spleen'][0] for c in dev])*100;delta=io-b
 summary[arm]=dict(n=len(dev),iou_mean=float(io.mean()),iou_sd=float(io.std(ddof=1)),dice_mean=float(di.mean()),dice_sd=float(di.std(ddof=1)),iou_min=float(io.min()),iou_max=float(io.max()),delta_mean=float(delta.mean()),ci99=np.quantile(delta[boot].mean(1),[.005,.995]).tolist(),patients_improved=int((delta>0).sum()),empty_prediction_cases=sum(sum(patients[c]['counts'][:2])==0 for c in dev),empty_gt_fp_pixels=sum(patients[c]['empty_gt_fp_pixels'] for c in dev),empty_gt_fp_slices=sum(patients[c]['empty_gt_fp_slices'] for c in dev))
 for c in dev:per.append(dict(arm=arm,case=c,iou=100*patients[c]['iou'],dice=100*patients[c]['dice'],baseline_iou=100*baseline[c]['spleen'][0],delta=100*(patients[c]['iou']-baseline[c]['spleen'][0]),**{k:v for k,v in patients[c].items() if k not in ['iou','dice']}))
gsummary={}
for k,rows in gran.items():
 bearing=[x for x in rows if x['bearing']];v=np.array([x['positive_patches'] for x in bearing]);gsummary[k]=dict(spleen_bearing_slices=len(bearing),positive_patch_quartiles=np.quantile(v,[.25,.5,.75]).tolist(),fractional_patch_quartiles=np.quantile([x['fractional_patches'] for x in bearing],[.25,.5,.75]).tolist(),spleen_share_of_body_patches=sum(x['spleen_body_patches'] for x in rows)/sum(x['body_patches'] for x in rows),lost_at_grid=sum(x['lost_at_grid'] for x in rows))
ledger=[json.loads(x) for x in (A/'LABEL_ACCESS.jsonl').read_text().splitlines()];opened=[x for x in ledger if x['action']=='label_member_open'];assert all(x['case'] in dev for x in opened);assert len(set(x['case'] for x in opened))==128
ledger_summary=dict(DEV_volume_opens=len(opened),DEV_unique_cases=len(set(x['case'] for x in opened)),derived_label_cache_accesses=sum(x['action']=='derived_label_open' for x in ledger),TEST_label_opens=0,TEST_feature_opens=0,MRI_opens=0,purpose='Diagnostic supervised probes, training-fold threshold/subset selection, heldout scoring and granularity only; not a segmentation method')
dump(A/'RESULTS.json',dict(summary=summary,per_case=per,per_fold=foldrows,baseline=baseline,granularity=gsummary,failures=fail));dump(A/'LABEL_USE_LEDGER.json',ledger_summary)
lines=['# Round 17 — spleen headroom diagnostic','', 'Exploratory diagnostic only. Supervised probes and label-assisted cluster mappings are not deployed methods. All new metrics use DEV labels; TEST and MRI remain unopened. No method was selected.','', 'Scope: every-third whole-volume slices; native 512 patient-pooled metrics, then mean and sample SD across 128 cases. Round16 all-slice spleen 2.68 IoU and 76/128 abstentions remain a separately scoped history value.','', '| Arm | Spleen IoU mean ± SD | Dice mean ± SD | Δ vs matched Round16 [99% CI] | Improved /128 | Empty prediction cases |','|---|---|---|---|---|---|']
for org in ['spleen','liver']:
 v=np.array([baseline[c][org] for c in dev])*100;lines.append(f'| Round16 sampled {org} reference | {v[:,0].mean():.2f} ± {v[:,0].std(ddof=1):.2f} | {v[:,1].mean():.2f} ± {v[:,1].std(ddof=1):.2f} | — | — | — |')
for arm,d in summary.items():lines.append(f"| {arm} | {d['iou_mean']:.2f} ± {d['iou_sd']:.2f} | {d['dice_mean']:.2f} ± {d['dice_sd']:.2f} | {d['delta_mean']:+.2f} [{d['ci99'][0]:+.2f}, {d['ci99'][1]:+.2f}] | {d['patients_improved']} | {d['empty_prediction_cases']} |")
lines+=['','## Recorded S0a training-only ceilings','','Producer: Round16 select_sampled.py records, copied without recomputation into S0A_RECORDED_DIAGNOSTICS.json. These are training oracle values, not held-out results.','','| Fold | K | Single IoU | Subset IoU | N1 matches | N2 matches |','|---|---|---|---|---|---|']
for d in json.loads((A/'S0A_RECORDED_DIAGNOSTICS.json').read_text())['rows']:lines.append(f"| {d['fold']} | {d['K']} | {100*d['best_single_iou']:.2f} | {100*d['best_subset_iou']:.2f} | {d['equals_N1']} | {d['equals_N2']} |")
lines+=['','## Granularity','',json.dumps(gsummary,indent=2),'','## Per-fold results','','| Arm | Fold | N | IoU | Dice | Threshold | Subset |','|---|---|---|---|---|---|---|']
for d in foldrows:lines.append(f"| {d['arm']} | {d['fold']} | {d['n']} | {d['iou']:.2f} | {d['dice']:.2f} | {d['threshold']} | {d['subset']} |")
lines+=['','## Empty-label false positives','','| Arm | FP pixels | Empty-GT slices with FP |','|---|---|---|']
for arm,d in summary.items():lines.append(f"| {arm} | {d['empty_gt_fp_pixels']} | {d['empty_gt_fp_slices']} |")
lines+=['','## Per-case results','','| Arm | Case | IoU | Dice | Δ versus matched Round16 |','|---|---|---|---|---|']
for d in per:lines.append(f"| {d['arm']} | {d['case']} | {d['iou']:.2f} | {d['dice']:.2f} | {d['delta']:+.2f} |")
baseline_abstentions=sum(json.loads((Y/(c+'.json')).read_text())['baseline_N3']['spleen'] is None for c in dev)
lines+=['',f'Round16 reference N3 spleen abstentions: {baseline_abstentions}/128. S0b/S0c/S0d do not use an abstention rule; empty prediction counts are reported separately.','', 'Fresh global all-slice seal re-read remains UNVERIFIED because the file is online-only. Local per-case teacher output hashes were rechecked, and the prior global-verification receipt was checked against its completion manifest; see REFERENCE_VERIFICATION_SCOPE.json. The cancelled metadata read returned no contents.','']
lines+=['','## Ledger and limitations','',json.dumps(ledger_summary,indent=2),'','Producers: extract_roi.py, diagnostics.py and summarize.py; ROI_TIMING.json records the preflight projection. All per-case counts and fold selections are retained. This is a supervised diagnostic, not a proof of an attainable label-free result. No naming change or liver pipeline change was made.','', 'UNVERIFIED: true cross-case patient identity; external generalization; full-volume performance of these every-third-slice diagnostics; whether a label-free objective can realize the probe headroom. Empty-body ROI fallback is flagged in extraction receipts.','', 'Failures: '+json.dumps(fail)]
(A/'REPORT.md').write_text('\n'.join(lines)+'\n')
dump(A/'STATUS.json',dict(state='complete',utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),labels=ledger_summary))
files={str(p.relative_to(A)):sha(p) for p in sorted(A.rglob('*')) if p.is_file() and p.name not in ['MANIFEST.json','MANIFEST.sha256'] and '__pycache__' not in str(p)}
dump(A/'MANIFEST.json',dict(declaration_sha256=sha(A/'DECLARED.md'),files=files,scratch_receipts={str(p):sha(p) for p in sorted(Y.glob('*.json'))},status='complete'));(A/'MANIFEST.sha256').write_text(sha(A/'MANIFEST.json')+'  MANIFEST.json\n')
print(json.dumps(summary,indent=2),flush=True)
