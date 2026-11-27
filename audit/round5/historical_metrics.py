from common import *
R=guard();rows=[]
for arm,name in [('untrained','untrained_results.json'),('frozen','frozen_results.json')]:
 path=ROOT/'audit/colocated/verify2'/name;data=read(path)['results']
 for seed,value in data.items():
  for kind in ['hard','F1']:
   for res in ['224','512']:
    pats=value['rules']['N3'][kind][res]['patients'];rr=[]
    for pid,v in pats.items():
     tp,fp,fn=v['tp'],v['fp'],v['fn'];rr.append(dict(patient=pid,tp=tp,fp=fp,fn=fn,iou=tp/max(1,tp+fp+fn),dice=2*tp/max(1,2*tp+fp+fn)))
    tp=sum(r['tp'] for r in rr);fp=sum(r['fp'] for r in rr);fn=sum(r['fn'] for r in rr)
    row=dict(arm=arm,seed=seed,method=kind,resolution=res,source=str(path.relative_to(ROOT)),source_sha256=sha(path),patients=rr,all_patient_pooled_iou=tp/max(1,tp+fp+fn),all_patient_pooled_dice=2*tp/max(1,2*tp+fp+fn))
    for metric in ['iou','dice']:
     a=np.array([r[metric] for r in rr]);row[metric]=dict(mean=float(a.mean()),population_sd=float(a.std()),sample_sd=float(a.std(ddof=1)))
    rows.append(row)
dump(OUT/'historical_metrics.json',rows)
for r in rows:
 if r['seed']=='0' and r['method']=='F1' and r['resolution']=='224':print(r['arm'],json.dumps({k:r[k] for k in ['all_patient_pooled_iou','iou','dice']}))
# Exact saved FINAL_PIPELINE summary, from per-patient seed observations.
seedpatients=[]
for seed in [0,1,2]:
 d=read(ROOT/f'audit/final_pipeline/inductive_seed{seed}_results.json');seedpatients.append(d['results']['F1']['patients'])
rr=[]
for pid in seedpatients[0]:rr.append(dict(patient=pid,**{m:float(np.mean([d[pid]['pooled']['224'][m] for d in seedpatients])) for m in ['iou','dice']}))
x={m:dict(mean=float(np.mean([r[m] for r in rr])),population_sd=float(np.std([r[m] for r in rr])),sample_sd=float(np.std([r[m] for r in rr],ddof=1))) for m in ['iou','dice']};dump(OUT/'frozen_patient_aggregation.json',dict(patients=rr,summary=x,source='audit/final_pipeline/inductive_seed{0,1,2}_results.json',definition='Average seeds within patient then equal-patient sample SD'))
print('Frozen patient aggregation',x)
