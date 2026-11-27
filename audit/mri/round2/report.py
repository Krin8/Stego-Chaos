"""Summarize fixed round-2 outputs; never selects an arm or edits sealed artifacts."""
import json, hashlib
from pathlib import Path
import numpy as np
O=Path(__file__).resolve().parent;B=O.parent
load=lambda p:json.loads(p.read_text())
S=load(O/'scores.json');P=load(B/'scores.json');G=load(O/'grid_ceilings.json');R=load(O/'crop_retention.json');N=load(O/'naming.json');C=load(O/'cluster_precision_recall.json')
orgs=['liver','right_kidney','left_kidney','spleen'];seqs=['T1DUAL','T2SPIR'];arms=[(8,'single'),(16,'single'),(16,'multi'),(32,'single'),(32,'multi')]
def table(headers,rows):return '\n'.join(['| '+' | '.join(headers)+' |','|'+'|'.join(['---']*len(headers))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def chosen(a,**kw):return [r for r in a if all(r.get(k)==v for k,v in kw.items())]
def mean(a,key='iou'):return np.mean([r['summary'][key]['mean'] for r in a])*100
summary=[]
for seq in seqs:
 for k,arm in arms:
  for o in orgs+['kidney']:
   for method in ['hard','soft_f1']:
    for scale in ['native','224']:
     rr=chosen(S,sequence=seq,k=k,arm=arm,organ=o,method=method,scale=scale);assert len(rr)==3
     old=chosen(P,sequence=seq,scope='transductive',k=k,organ=o,method=method,scale=scale)
     patients=[]
     for pid in [x['patient'] for x in rr[0]['patients']]:
      patients.append(dict(patient=pid,**{metric:float(np.mean([next(p[metric] for p in r['patients'] if p['patient']==pid) for r in rr])) for metric in ['iou','dice']}))
     out=dict(sequence=seq,k=k,arm=arm,organ=o,method=method,scale=scale,abstentions=sum(r['abstained'] for r in rr),cluster_counts=[r['cluster_count'] for r in rr],patients=patients)
     for metric in ['iou','dice']:
      a=np.array([r['summary'][metric]['mean'] for r in rr]);v=np.array([r[metric] for r in patients]);out[metric]=dict(mean=float(a.mean()),seed_sd=float(a.std(ddof=1)),patient_sd=float(v.std(ddof=1)),patient_min=float(v.min()),patient_max=float(v.max()),primary_mean=float(mean(old,metric)/100) if len(old)==3 else None)
     summary.append(out)
(O/'summary.json').write_text(json.dumps(summary,indent=2))
lines=['# MRI round 2: crop, grid resolution and fragmentation','',
'All arms are exploratory: all 20 labeled MRI patients per sequence have already been scored and informed earlier choices. No neural-network training, downloads or installations were performed. Primary MRI artifacts are unchanged. The full-frame and multi-cluster rules were recorded before their execution in [DECLARED.md](DECLARED.md).',
'', '## Evidence and label use',
'`grid_crop.py` → `grid_ceilings.json`, `crop_retention.json` and crop figures: labels used for oracle reconstruction, coverage and overlays. `stage_a.py` / `full_helpers.py` → frozen features, k-means, naming and predictions: no labels. `stage_b.py` → `scores.json`, `cluster_precision_recall.json`, `naming.json`: labels used only after seal verification for scoring and cluster diagnostics. `report.py` → `summary.json` and this report: aggregates existing outputs only. Every number below is sourced from those files. Original comparisons come from `../scores.json`.',
'Stage-A manifest SHA-256: `'+hashlib.sha256((O/'stageA_manifest.json').read_bytes()).hexdigest()+'`. Read ledgers: each sequence’s `stageA_ledger.json`, `grid_crop_ledger.json`, `stageB_ledger.json`.',
'', '## Measurement convention',
'IoU and Dice pool pixels across all slices of each patient, then give equal weight to patients. All scores are percentages. Summary tables average the three seed-specific patient means; ± is SD across seeds, not across patients. `summary.json` additionally reports sample SD/min/max over the 20 seed-averaged patient scores. `scores.json` contains per-seed patient mean/sample SD/min/max and patient confusion counts. Native frame is primary; 224 is secondary. Abstention is an empty mask.',
'', '## Grid majority-reconstruction diagnostic',
'Ground-truth labels define the cell assignments. These are diagnostics, not deployable predictions or universal upper bounds for image-guided refinement. Area resize, foreground fraction >0.5, nearest-neighbour inverse mapping; no F1.',
table(['Sequence','Frame','Grid','Liver IoU','Right kidney','Left kidney','Spleen'],[[seq,frame,g]+[f"{chosen(G,sequence=seq,frame=frame,grid=g,organ=o)[0]['summary']['iou']['mean']*100:.2f}" for o in orgs] for seq in seqs for frame in ['original_crop','full_frame'] for g in [14,28,56]]),
'', 'Complete per-patient IoU/Dice, sample SD and ranges: `grid_ceilings.json`.',
'', '## Crop and body-mask coverage',
'Coverage below pools organ pixels across patients. Full-frame geometric retention is 100% by construction. Body-token coverage is different: it measures organ pixels whose patch centres are eligible to fit k-means. Inference still assigns all patches. The body mask also remains in inherited intensity normalization and anatomical naming; it no longer clips prediction support.',
table(['Sequence','Organ','Original crop retained %','Full frame retained %','Eligible-body-token coverage %'],[[seq,o]+[f"{100*sum(r[key] for r in chosen(R,sequence=seq,organ=o))/sum(r['total'] for r in chosen(R,sequence=seq,organ=o)):.2f}" for key in ['original_inside','full_inside','body_eligible_inside']] for seq in seqs for o in orgs]),
'', 'Crop overlays: [T2 patient 15](figures/crop_T2SPIR_P15.png), [T1 patient 8](figures/crop_T1DUAL_P8.png); matching PDFs are saved beside them. Slice indices were fixed physical-order quartiles, not chosen by prediction quality.',
'', '## Native F1: primary versus full frame',
'Each cell is three-seed mean IoU / Dice. The primary used the original crop and all-patch fitting; round 2 uses full frame and body-token-only fitting. Both retain original per-slice normalization. This comparison changes crop and fitting-token inclusion together, so it cannot isolate their causal contributions.',
table(['Sequence','K','Arm','Organ','Primary IoU / Dice','Round2 IoU ± seedSD / Dice ± seedSD','Abstentions /3','Clusters seeds0,1,2'],[[r['sequence'],r['k'],r['arm'],r['organ'],'N/A' if r['iou']['primary_mean'] is None else f"{100*r['iou']['primary_mean']:.2f} / {100*r['dice']['primary_mean']:.2f}",f"{100*r['iou']['mean']:.2f} ± {100*r['iou']['seed_sd']:.2f} / {100*r['dice']['mean']:.2f} ± {100*r['dice']['seed_sd']:.2f}",r['abstentions'],str(r['cluster_counts'])] for r in summary if r['scale']=='native' and r['method']=='soft_f1' and r['organ'] in orgs]),
'', '## All arm summaries (hard and F1, native and 224)',
table(['Sequence','K','Arm','Method','Scale','Organ','IoU mean ± seedSD','Dice mean ± seedSD','Patient IoU range'],[[r['sequence'],r['k'],r['arm'],r['method'],r['scale'],r['organ'],f"{100*r['iou']['mean']:.2f} ± {100*r['iou']['seed_sd']:.2f}",f"{100*r['dice']['mean']:.2f} ± {100*r['dice']['seed_sd']:.2f}",f"{100*r['iou']['patient_min']:.2f}–{100*r['iou']['patient_max']:.2f}"] for r in summary]),
'', '## Naming selections and multi-cluster expansion',
'the N3 agreement gate is retained. An empty seed cannot be rescued by adding clusters. Multi-cluster additions use only fixed text-score and geometry criteria; their precision/recall diagnostics do not feed selection.',
table(['Sequence','K','Seed','N1','N2','N3','Multi subsets'],[[r['sequence'],r['k'],r['seed'],r['N1'],r['N2'],r['N3'],r['multi']] for r in N]),
'', '## Per-patient original crop and body-token coverage',
table(['Sequence','Patient','Organ','Original crop %','Full frame %','Body-token %'],[[r['sequence'],r['patient'],r['organ'],f"{100*r['original_retention']:.2f}",f"{100*r['full_retention']:.2f}",f"{100*r['body_token_retention']:.2f}"] for r in R]),
'', '## Per-patient native F1 alongside primary',
'Cells show primary → round2 IoU / Dice, or N/A where no primary K32/combined-kidney counterpart exists. No patient or seed is omitted. Other methods/scales are fully available in `scores.json`.',
]
rows=[]
for r in S:
 if r['method']!='soft_f1' or r['scale']!='native':continue
 old=chosen(P,sequence=r['sequence'],scope='transductive',k=r['k'],seed=r['seed'],organ=r['organ'],method='soft_f1',scale='native');old={p['patient']:p for p in old[0]['patients']} if old else {}
 for p in r['patients']:
  prev=old.get(p['patient']);rows.append([r['sequence'],r['k'],r['arm'],r['seed'],p['patient'],r['organ'],'N/A' if prev is None else f"{prev['iou']*100:.2f} / {prev['dice']*100:.2f}",f"{p['iou']*100:.2f} / {p['dice']*100:.2f}"])
lines.append(table(['Sequence','K','Arm','Seed','Patient','Organ','Primary IoU/Dice','Round2 IoU/Dice'],rows))
lines+=['','## Every K16/K32 cluster: label-using fragmentation diagnostic','All native pixels, including outside-body positions, are counted. Clusters are evaluated independently for each organ; combined kidney is also included. Precision and recall do not select predictions.',table(['Sequence','K','Seed','Organ','Cluster','Precision %','Recall %','IoU %','Organ pixels','Predicted pixels'],[[r['sequence'],r['k'],r['seed'],r['organ'],r['cluster'],f"{r['precision']*100:.2f}",f"{r['recall']*100:.2f}",f"{r['iou']*100:.2f}",r['organ_pixels'],r['predicted_pixels']] for r in C])]
lines.insert(3,(O/'INTERPRETATION.md').read_text())
(O/'ROUND2.md').write_text('\n\n'.join(lines)+'\n')
print('WROTE',O/'ROUND2.md',len(summary),'summary rows')
