from helpers import *
R=guard();S=read(OUT/'scores.json');D=read(OUT/'naming_diagnostics.json');summary=[];diag=[]
rules=['N1','baseline_N2','rank_N2','gate_N2','baseline_N3','rank_N3','gate_N3']
def find(rows,**kw):return [r for r in rows if all(r[k]==v for k,v in kw.items())]
def tab(head,rows):return '\n'.join(['| '+' | '.join(head)+' |','|'+'|'.join(['---']*len(head))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def pct(x):return f'{100*x:.2f}'
for k in [8,16]:
 for rule in rules:
  for o in ORGANS:
   for scale in ['native','224']:
    for method in ['hard','soft_f1']:
     z=find(S,k=k,rule=rule,organ=o,scale=scale,method=method);assert len(z)==3
     patients=[dict(patient=p['patient'],**{m:float(np.mean([next(x[m] for x in r['patients'] if x['patient']==p['patient']) for r in z])) for m in ['iou','dice']}) for p in z[0]['patients']]
     row=dict(k=k,rule=rule,organ=o,scale=scale,method=method,selections=[r['selected'] for r in z],abstentions=sum(r['abstained'] for r in z),nonzero_patient_fraction=float(np.mean([r['nonzero_patient_fraction'] for r in z])),patients=patients)
     for m in ['iou','dice']:
      a=np.array([r['summary'][m]['mean'] for r in z]);b=np.array([r[m] for r in patients]);row[m]=dict(mean=float(a.mean()),seed_sd=float(a.std(ddof=1)),patient_sd=float(b.std(ddof=1)),patient_min=float(b.min()),patient_max=float(b.max()))
     summary.append(row)
  for o in ['liver','spleen','kidney']:
   z=find(D,k=k,rule=rule,organ=o);diag.append(dict(k=k,rule=rule,organ=o,selections=[r['selected'] for r in z],abstentions=sum(r['selected'] is None for r in z),majority_matches=sum(r['majority_match'] for r in z),optimal_matches=sum(r['optimal_match'] for r in z),majority_available=sum(r['majority'] is not None for r in z)))
(OUT/'summary.json').write_text(json.dumps(summary,indent=2));(OUT/'naming_summary.json').write_text(json.dumps(diag,indent=2))
lines=['# Round 4: fixed MRI N2 ranking test','Exploratory T2, repaired body mask, K8/K16, seeds0–2, transductive20patients/492slices. These patients have informed earlier choices. No features, centres, N1, input normalization or F1 parameters changed. Labels used only after sealing for scoring and diagnostic matching. No winner selected or deployed.','Declaration: [DECLARED.md](DECLARED.md). Exact formula: [ranking.py](ranking.py). Predictions: [stage_a.py](stage_a.py). Scores: [score.py](score.py) → scores.json, naming_diagnostics.json. This report: report.py → summary.json, naming_summary.json.','Native F1 is primary. Pixel counts pool across slices within each patient, then average patients equally, then average seeds. ± below is sampleSD across three seed means; patientSD and range retained separately. Abstentions count dataset-level fits (out of3) and yield empty predictions.']
if (OUT/'INTERPRETATION.md').exists():lines.append((OUT/'INTERPRETATION.md').read_text())
for k in [8,16]:
 rows=[]
 for rule in rules:
  for o in ORGANS[:4]:
   r=find(summary,k=k,rule=rule,organ=o,scale='native',method='soft_f1')[0]
   rows.append([rule,o,f"{pct(r['iou']['mean'])} ± {pct(r['iou']['seed_sd'])}",f"{pct(r['dice']['mean'])} ± {pct(r['dice']['seed_sd'])}",f"{pct(r['abstentions']/3)} ({r['abstentions']}/3)",pct(r['nonzero_patient_fraction'])])
 lines.extend([f'## K{k} native F1',tab(['Rule','Organ','IoU % ±seedSD','Dice % ±seedSD','Abstention%','Patients with nonzero IoU%'],rows)])
lines+=['## Label-using diagnostic only', 'Optimal=max raw-singlecluster IoU on native cohort pixels; majority=cluster with >50% precision covering most organ pixels. Kidney refers to combined kidneys. No matches awarded for None/None; no diagnostic choice changes predictions.',tab(['K','Rule','Organ','Selections seeds0/1/2','Abstentions/3','Majority matches/3','Majority available/3','Optimal matches/3'],[[r[k] for k in ['k','rule','organ','selections','abstentions','majority_matches','majority_available','optimal_matches']] for r in diag])]
lines+=['## Exact naming rankings and margins']
for k in [8,16]:
 for seed in [0,1,2]:
  v=read(OUT/f'k{k}_s{seed}/naming.json');rows=[]
  for o,a in v['ranking'].items():
   for r in a['candidates']:rows.append([o,r['cluster'],f"{r['position']:.5f}",f"{r['compactness']:.5f}",f"{r['continuity']:.5f}",f"{r['score']:.5f}",a['margin'],a['accepted']])
  lines+=[f'K{k}, seed{seed}',tab(['Organ','Cluster','Position','Compactness','Continuity','Total','Top lead','Gate accepts top'],rows)]
lines+=['## Complete native and 224, hard and F1 summary',tab(['K','Rule','Organ','Scale','Method','IoU%','Dice%','IoU seedSD','IoU patientSD','IoU patient min–max'],[[r['k'],r['rule'],r['organ'],r['scale'],r['method'],pct(r['iou']['mean']),pct(r['dice']['mean']),pct(r['iou']['seed_sd']),pct(r['iou']['patient_sd']),f"{pct(r['iou']['patient_min'])}–{pct(r['iou']['patient_max'])}"] for r in summary]),'## Per-patient native F1 (seed averages)',tab(['K','Rule','Organ','Patient','IoU%','Dice%'],[[r['k'],r['rule'],r['organ'],p['patient'],pct(p['iou']),pct(p['dice'])] for r in summary if r['scale']=='native' and r['method']=='soft_f1' and r['organ']!='kidney' for p in r['patients']]),'## Fixed-slice figures','Seed0 fixed in advance, no best-seed selection. The same eight original T2 slices, native geometry, actual filled F1 masks: [K8](figures/k8_seed0_fixed8.png), [K16](figures/k16_seed0_fixed8.png).','## Integrity and label-use ledger',f"StageA manifest SHA256: `{sha(OUT/'stageA_manifest.json')}`. stageA_ledger.json records image-only reads; predictions and scripts sealed before StageB. score.py checks the complete seal before opening labels. stageB_started.json and stageB_ledger.json record scoring times. verification.json records hash and baseline checks. No source/sealed data was changed. IMPLEMENTATION_NOTES.md records the pre-scoring JSON type correction; no parameter changed and no failed scored run occurred.",'## Limitations','UNVERIFIED: untouched-patient/cohort performance; T1 response to this new scoring rule (not tested); independently causal effects of position, compactness and continuity (combined by approval); optimal weights/thresholds (not tuned); anatomical correctness of a fixed region centre, global centroid, or adjacent-overlap score. Dataset-level naming can prefer smooth non-organ anatomy. No organ-specific MRI intensity model or new normalization arm is implemented; current MRI already has percentile normalization and no HU selection rule.']
(OUT/'ROUND4.md').write_text('\n\n'.join(lines)+'\n');print('Summary rows',len(summary))
for k in [8,16]:
 for rule in rules:
  z=find(summary,k=k,rule=rule,scale='native',method='soft_f1');print(k,rule,[(r['organ'],pct(r['iou']['mean']),pct(r['dice']['mean']),r['abstentions']) for r in z if r['organ']!='kidney'])
