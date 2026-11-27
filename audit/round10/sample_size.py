from runtime import *
install('sample_size')
import csv,math
import numpy as np
from scipy.stats import t
source=ROOT/'audit/round9/PER_PATIENT.csv';frozen=json.loads((ROOT/'audit/round9/FROZEN_V31.json').read_text())
with source.open() as f:allrows=list(csv.DictReader(f))
ns=[10,20,30,50,75,100,150,200];rows=[];series=[]
for seq,s in frozen['settings'].items():
 arm=f'base_s{s["scale_multiplier"]:g}_t{s["threshold"]:g}'
 r=[x for x in allrows if x['group']==seq+'_448' and x['arm']==arm and x['kind']=='F1' and x['scale']=='native']
 organs=['liver'] if seq=='CT' else ['liver','right_kidney','left_kidney','spleen']
 patients=sorted({x['patient'] for x in r},key=int);assert len(patients)==20
 by={(x['patient'],x['organ']):x for x in r};assert len(by)==len(r)==20*len(organs)
 for organ in organs+(['four_organ_mean'] if seq!='CT' else []):
  selected=organs if organ=='four_organ_mean' else [organ]
  for metric in ['iou','dice']:
   values=np.array([np.mean([float(by[p,o][metric]) for o in selected])*100 for p in patients]);sd=float(values.std(ddof=1))
   series.append(dict(sequence=seq,organ=organ,metric=metric,arm=arm,patient_ids=patients,patient_values_percentage_points=values.tolist(),development_n=20,mean=float(values.mean()),sample_sd=sd))
   for n in ns:rows.append(dict(sequence=seq,organ=organ,metric=metric,development_sd_points=sd,n=n,ci95_half_width_points=float(t.ppf(.975,n-1)*sd/math.sqrt(n))))
(OUT/'SAMPLE_SIZE.json').write_text(json.dumps(dict(source=str(source),source_sha256=sha(source),raw_labels_reopened=0,label_use='Reuses existing label-derived patient scores only, for variance planning',formula='t.ppf(.975,n-1)*sample_sd/sqrt(n)',series=series,planning=rows),indent=2)+'\n')
with (OUT/'SAMPLE_SIZE.csv').open('x',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
lines=['# External sample-size / precision planning','',f'Producer: `sample_size.py`; source: `{source}`; SHA256 `{sha(source)}`. Frozen V3.1-base448 F1 native rows; 20 existing development patient scores per sequence. No masks opened. Both means and SDs are percentages, so half-widths are percentage points.','', 'Approximation: t(0.975,n−1) × development sample SD / sqrt(n). This is a conventional mean-CI precision estimate, not the exact width of the future percentile bootstrap CI, not a minimum-power calculation, and not a guarantee on a different acquisition cohort. External performance/heterogeneity may differ substantially. MRI four-organ SD uses the per-patient arithmetic mean, preserving within-patient correlation; it is not the mean of organ SDs.','']
for metric in ['iou','dice']:
 lines += [f'## {metric.upper()} — approximate 95% CI half-width','', '|Sequence / endpoint|Development SD|'+'|'.join('n='+str(n) for n in ns)+'|','|'+'---|'*(2+len(ns))]
 for s in series:
  if s['metric']!=metric:continue
  rr=[x for x in rows if x['sequence']==s['sequence'] and x['organ']==s['organ'] and x['metric']==metric]
  lines.append(f'|{s["sequence"]} / {s["organ"]}|{s["sample_sd"]:.3f}|'+ '|'.join(f'{x["ci95_half_width_points"]:.3f}' for x in rr)+'|')
 lines.append('')
lines+=['USER must choose and freeze the sample-size/precision requirement before any external prediction. No target or minimum n is inferred from these development estimates.']
(OUT/'SAMPLE_SIZE.md').write_text('\n'.join(lines)+'\n')
print('Wrote precision tables from existing scored CSV; zero mask opens.')
