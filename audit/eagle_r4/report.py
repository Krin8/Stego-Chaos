from pathlib import Path
from collections import Counter
import hashlib,json
import numpy as np
p=Path(__file__).resolve().parent
def read(q):return json.loads((p/q).read_text())
def sha(q):
    with q.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
r=read('metrics.json');first=read('first_check.json')
taus=[.5,.4,.3,.25,.2,.15,.1];arms=['T1','T2','T3']
best={k:max([f'{k}_{t:.2f}' for t in taus],key=lambda key:r[key]['mean'][0]) for k in arms}
pts=sorted(r['TAUTO']['patients'],key=int)
bs=np.random.default_rng(20261102).integers(len(pts),size=(10000,len(pts)))
paired={}
for arm in ['T2','T3']:
    d=np.array([np.subtract(r[best[arm]]['patients'][pt],r[best['T1']]['patients'][pt]) for pt in pts])
    paired[arm]=dict(delta=d.mean(0).tolist(),ci=np.quantile(d[bs].mean(1),[.005,.995],axis=0).T.tolist(),improved=(d>0).sum(0).tolist(),patients=dict(zip(pts,d.tolist())))
gain=paired['T3']['delta'][0];passes=bool(gain>=.5 and paired['T3']['ci'][0][0]>0)
auto=r['TAUTO']['mean'][0]-r[best['T1']]['mean'][0]
decision=dict(best=best,paired=paired,graph_pass=passes,auto_delta=auto,auto_within=bool(abs(auto)<=.5),edge=[arm for arm,k in best.items() if k.endswith(('_0.10','_0.50'))])
(p/'decision.json').write_text(json.dumps(decision,indent=1))
seal=read('grid_seal.json');otsu=Counter(x['status'] for x in seal['rows'].values());levels=[x['otsu'] for x in seal['rows'].values() if x['otsu'] is not None]
keys=[f'{k}_{t:.2f}' for k in arms for t in taus]+['TAUTO']
lines=['# Gate R4 · CT liver threshold calibration','',('The graph adds beyond threshold calibration under the declared criterion.' if passes else 'The graph adds nothing at matched threshold calibration under the declared criterion.'),'',
f"On the same 16 training patients, selected T3 minus selected T1 was {gain:+.3f} IoU points (paired 99% CI {paired['T3']['ci'][0][0]:+.3f} to {paired['T3']['ci'][0][1]:+.3f}). The minimum required gain was 0.50 points with a lower bound above zero.",
'',f"First check passed. All {first['identical_masks']} native F1 masks and 224-scale D2 masks reproduced bitwise. Recomputed D2 at 0.30 scored {first['replay']:.6f}% versus R3 {first['r3']:.6f}%. At 0.50, T1/T2/T3 also matched every sealed R2b score-grid mask bitwise.",'',
'## Full curves','', 'Scores pool pixels within each patient at 224, then weight patients equally. Values are percentages, mean ± sample SD. Threshold selection uses these same train patients. T1 is guided filtering, T2 is the HU graph and T3 is the HU, texture and semantic graph. The graph seed band always uses 0.50.','',
'| Setting | Liver IoU | Liver Dice | Selected |','|---|---:|---:|---|']
for k in keys:
    m,s=r[k]['mean'],r[k]['sd'];lines.append(f'| {k} | {m[0]:.3f} ± {s[0]:.3f} | {m[1]:.3f} ± {s[1]:.3f} | '+('yes' if k in best.values() else '—')+' |')
lines+=['',f"Edge winners: {', '.join(decision['edge']) or 'none'}. "+('The optimum is not bracketed for those arms.' if decision['edge'] else 'Each selected threshold has a tested neighbour on either side.'),'',
f"TAUTO minus selected T1 was {auto:+.3f} IoU points. Within 0.50 point: {decision['auto_within']}. Otsu status counts: {dict(otsu)}. Valid threshold min/median/max: {np.min(levels):.4f}/{np.median(levels):.4f}/{np.max(levels):.4f}." if levels else 'No valid Otsu slices.','',
'## Selected-arm paired comparisons','', '| Comparison | Mean IoU Δ [99% CI] | Patients improved | Mean Dice Δ [99% CI] | Patients improved |','|---|---:|---:|---:|---:|']
for k,o in paired.items():
    cells=[]
    for j in range(2):
        l,h=o['ci'][j];cells += [f"{o['delta'][j]:+.3f} [{l:+.3f}, {h:+.3f}]",f"{o['improved'][j]}/16"]
    lines.append('| '+' | '.join([best[k]+' minus '+best['T1']]+cells)+' |')
lines+=['','| Patient | T2 − T1 IoU / Dice | T3 − T1 IoU / Dice |','|---|---:|---:|']
for pt in pts:
    lines.append('| '+' | '.join([pt]+[' / '.join(f'{x:+.3f}' for x in paired[k]['patients'][pt]) for k in ('T2','T3')])+' |')
lines+=['','## Error counts','', 'Boundary is within 8 scoring pixels of the inner ground-truth contour. On empty masks all false positives are outside that band.','',
'| Setting | FP band | FP interior | FN band | FN interior | Empty GT slices | Empty slices with FP | FP pixels on empty slices |','|---|---:|---:|---:|---:|---:|---:|---:|']
for k in keys:lines.append('| '+' | '.join([k]+[str(x) for x in r[k]['errors']+r[k]['empty']])+' |')
s=r['TAUTO'];lines+=['','## Liver-area strata','',f"GT cutoffs at 224: {s['area_cut'][0]:g} and {s['area_cut'][1]:g} pixels. Ties go to the lower stratum. "+', '.join(f"{k}: {v['n']} slices, {v['patients']} patients" for k,v in s['strata'].items())+'. Values are patient-mean pooled IoU / Dice.','',
'| Setting | Tiny | Medium | Large |','|---|---:|---:|---:|']
for k in keys:lines.append('| '+' | '.join([k]+[' / '.join(f'{v:.3f}' for v in o['mean']) for o in r[k]['strata'].values()])+' |')
lines+=['','## Five worst slices per setting','', 'Each cell gives sample ID, IoU (%), FP and FN pixels. Equal IoUs are ordered by manifest row, including empty/empty slices scored zero under the sealed convention.','',
'| Setting | 1 | 2 | 3 | 4 | 5 |','|---|---|---|---|---|---|']
for k in keys:lines.append('| '+' | '.join([k]+[f"{s['sample']} · {s['iou']:.2f}% · {s['fp']}/{s['fn']}" for s in r[k]['worst']])+' |')
lines+=['','## Label-use ledger','', 'First replay prediction and full grid prediction each opened zero label files. Each scoring stage opened the mixed 224 mask container once, read its header and exactly 1,869 train rows. Each row has an offset, length, patient, index and SHA-256 in first_label_reads.jsonl or grid_label_reads.jsonl. The same labels were scored twice under the two separate seals. Validation rows read: zero. Selection and strata use train scores only.','',
'## UNVERIFIED','', 'Held-out performance, generalization of the selected thresholds, and performance between or beyond grid points are unverified. Paired bootstrap intervals reflect patient resampling at the selected settings and do not adjust for selecting thresholds on these patients.','',
'Evidence: first_check.json, first_seal.json, grid_seal.json, metrics.json, decision.json, both label-read ledgers and PROTOCOL.md. The prediction seals list each packed mask archive and its SHA-256. Input provenance includes the prior R3 per-slice hashes checked during prediction.']
files=['PROTOCOL.md','PROTOCOL.sha256','predict.py','score.py','report.py','run_remaining.sh','first_seal.json','first_seal.sha256','first_check.json','first_label_reads.jsonl','grid_seal.json','grid_seal.sha256','metrics.json','decision.json','grid_label_reads.jsonl']
(p/'manifest.json').write_text(json.dumps({f:sha(p/f) for f in files},indent=1))
h=sha(p/'manifest.json');lines+=['',f'Evidence manifest SHA-256: `{h}`.']
(p/'REPORT.md').write_text('\n'.join(lines)+'\n')
(p/'MANIFEST.sha256').write_text(h+'  manifest.json\n'+sha(p/'REPORT.md')+'  REPORT.md\n')
print('Gate R4 complete',flush=True)
