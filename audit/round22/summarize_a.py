import json,hashlib
from pathlib import Path
import numpy as np
A=Path(__file__).resolve().parent
rows=[json.loads(p.read_text()) for p in sorted((A/'part_a_cases').glob('*.json'))]
assert len(rows)==128
failure=json.loads((A.parent/'round20/RESULTS.json').read_text())['failure']
def histstats(items):
 d={}
 for v,n in items:
  for x,c in zip(v,n):d[x]=d.get(x,0)+c
 v=np.array(sorted(d));n=np.array([d[x] for x in v]);N=int(n.sum())
 if not N:return dict(voxels=0,mean=None,quartiles=None)
 cumulative=n.cumsum()
 def quant(q):
  p=(N-1)*q;l=int(np.floor(p));h=int(np.ceil(p));return float(v[np.searchsorted(cumulative,l,side='right')]*(h-p)+v[np.searchsorted(cumulative,h,side='right')]*(p-l)) if h!=l else float(v[np.searchsorted(cumulative,l,side='right')])
 return dict(voxels=N,mean=float(np.dot(v,n)/N),quartiles=[quant(q) for q in [.25,.5,.75]],fractions=dict(air_lt_minus200=float(n[v< -200].sum()/N),fat_minus150_to_minus30=float(n[(v>=-150)&(v<=-30)].sum()/N),soft_0_to120=float(n[(v>=0)&(v<=120)].sum()/N),bone_gt200=float(n[v>200].sum()/N)))
result=dict(scope='all native slices',groups={})
lines=['# Part A — exploratory diagnostic, all native slices','', '| Set | Organ | Cases | B1 IoU % | Component-oracle IoU % | Non-best B1 cases |','|---|---|---:|---:|---:|---:|']
for org in ['liver','spleen']:
 for group in ['all128','Round20_failures']:
  selected=[r for r in rows if group=='all128' or any(f['case']==r['case'] and f['organ']==org for f in failure)]
  vals=[r['organs'][org] for r in selected];k=org+'_'+group
  entry=dict(cases=len(vals),B1_patient_mean_iou=float(np.mean([v['B1_iou'] for v in vals])),oracle_patient_mean_iou=float(np.mean([v['oracle_iou'] for v in vals])),B1_nonbest_cases=sum(v['B1_nonbest'] for v in vals),HU={t:histstats([v[t+'_HU'] for v in vals]) for t in ['TP','FP']},FP_bbox={b:sum(v['FP_bbox'][b] for v in vals if v['FP_bbox'] is not None) for b in ['inside','outside_le10','gt10_le30','gt30']},GT_absent_cases=sum(v['GT_absent'] for v in vals))
  total=sum(entry['FP_bbox'].values());entry['FP_bbox_shares']={b:n/total if total else 0 for b,n in entry['FP_bbox'].items()};result['groups'][k]=entry
  lines.append(f"| {group} | {org} | {len(vals)} | {100*entry['B1_patient_mean_iou']:.4f} | {100*entry['oracle_patient_mean_iou']:.4f} | {entry['B1_nonbest_cases']} |")
lines+=['','Oracle uses GT to pick a component and is not deployable. HU and distance distributions pool voxels; IoU averages patients. Tissue intervals do not partition all HU values. Non-best requires strictly lower IoU; equal-IoU ties are not failures.','', '| Set/organ | Voxels | Type | Mean HU | Q1 / median / Q3 | Air fraction | Fat fraction | Soft fraction | Bone fraction |','|---|---:|---|---:|---|---:|---:|---:|---:|']
for k,e in result['groups'].items():
 for t,h in e['HU'].items():
  f=h['fractions'];lines.append(f"| {k} | {h['voxels']} | {t} | {h['mean']:.3f} | {' / '.join(f'{x:.3f}' for x in h['quartiles'])} | {f['air_lt_minus200']:.5f} | {f['fat_minus150_to_minus30']:.5f} | {f['soft_0_to120']:.5f} | {f['bone_gt200']:.5f} |")
lines+=['','| Set/organ | FP inside GT box | Outside ≤10mm | >10–30mm | >30mm |','|---|---:|---:|---:|---:|']
for k,e in result['groups'].items():lines.append('| '+k+' | '+' | '.join(str(e['FP_bbox'][b]) for b in ['inside','outside_le10','gt10_le30','gt30'])+' |')
(A/'PART_A_RESULTS.json').write_text(json.dumps(result,indent=2)+'\n');(A/'PART_A.md').write_text('\n'.join(lines)+'\n')
