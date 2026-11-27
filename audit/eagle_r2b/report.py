from pathlib import Path
import json,hashlib
import numpy as np
p=Path(__file__).resolve().parent
def read(name):return json.loads((p/name).read_text())
def sha(q):
    with q.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def logs(name):return [json.loads(l) for l in (p/name).read_text().splitlines()]
panel=logs('panel_rows.jsonl');dec=read('panel_decision.json');tests=read('tests.json')
lines=['# Gate R2b | native graph refinement','','Status: '+('train16 scoring complete' if (p/'train_metrics.json').exists() else 'panel passed; full train16 scores pending')+'.','',
'Gate R2 stopped on train slice 0 with out-of-range probabilities (W2 r6 minimum about −5e31; W1 r16 maximum 3.35). Weight underflow and disconnected or weakly anchored unknowns are suspected. Exact conditioning was unmeasured. The sigma floor, log weights, connectivity policy and solver checks were declared without labels.','','## Unit tests','','| Test | Maximum solution error | Residual | Probability range |','|---|---:|---:|---|']
for k,r in tests.items():lines.append(f"|{k}|{r['max_error']:.3g}|{r['residual']:.3g}|{r['min']:.3g} to {r['max']:.3g}|")
lines+=['','## Eight-image sanity panel','','Native F1 differences: '+str([r['parity_diff'] for r in panel])+'. Both-empty area ratios count as 1. Unseeded counts sum unknown components across images. The zero residual for soft-only denotes no solve.','','| Setting | Max residual | Probability min | Probability max | Unseeded components | Min–max patient area ratio |','|---|---:|---:|---:|---:|---:|']
for k,rat in dec['ratios'].items():
    vals=[r['stats'][k] for r in panel];areas=list(rat.values());lines.append(f"|{k}|{max(r['residual'] for r in vals):.3g}|{min(r['min'] for r in vals):.10g}|{max(r['max'] for r in vals):.10g}|{sum(r['unseeded'] for r in vals)}|{min(areas):.5f}–{max(areas):.5f}|")
lines+=['','Panel semantic factors (min, p05, median, p95, max and SD), per slice:']
for r in panel:lines.append(f"- Row {r['index']}: "+', '.join(f'{v:.6g}' for v in r['semantic']['quantiles'])+f"; SD {r['semantic']['sd']:.6g}.")
ledger={'synthetic_label_opens':0,'panel_label_opens':0,'prediction_label_opens':0}
for split in ['train','val']:
    if not (p/(split+'_metrics.json')).exists():continue
    res=read(split+'_metrics.json');diff=read(split+'_binary_differences.json');rows=logs(split+'_rows.jsonl')
    ledger[split+'_mask_header_opens']=1;ledger[split+'_mask_row_reads']=len(logs(split+'_label_reads.jsonl'))-1
    lines+=['','## '+split+' patient-mean scores at 224, %','','| Setting | IoU ± SD | Dice ± SD | Mean-slice IoU | Δ IoU [99% CI], improved vs F1 | Δ IoU [99% CI], improved vs soft | FP band/interior | FN band/interior | Filter/finish s per slice (shared work below) |','|---|---:|---:|---:|---|---|---|---|---:|']
    for k,r in res.items():
        m,sd=r['mean'],r['sd'];parts=[]
        for base in ['F1','soft']:
            z=r['paired'][base];lo,hi=z['ci99'][0];parts.append(f"{z['mean'][0]:+.3f} [{lo:+.3f}, {hi:+.3f}], {z['improved'][0]}/{len(r['patients'])}")
        fb,fi,nb,ni=r['errors'];lines.append(f"|{k}|{m[0]:.3f} ± {sd[0]:.3f}|{m[1]:.3f} ± {sd[1]:.3f}|{m[2]:.3f}|"+'|'.join(parts)+f"|{fb}/{fi}|{nb}/{ni}|{np.mean([v['seconds'][k] for v in rows]):.4f}|")
    lines+=['','Shared runtime: '+str({k:round(float(np.mean([r['seconds'].get(k,0) for r in rows])),4) for k in ['shared_input','HU_graph','texture_graph','semantic_graph','wall']})+'.','Empty M0 slices: '+str(sum(r['empty_M0'] for r in rows))+'.','',f'[{split} per-patient paired IoU and Dice deltas, Dice intervals, per-patient scores and worst five slices per setting]({split}_metrics.json).']
    if diff:lines+=['','Differing 224-frame pixels versus W1 at the same radius (zero = identical): '+str(diff)+'.']
if (p/'freeze.json').exists():
    fr=read('freeze.json');lines+=['','Selected settings: '+', '.join(fr['chosen'])+'. Passed: '+(', '.join(fr['passes']) or 'none')+'.']
    if not fr['passes']:lines.append('Validation labels stayed closed.')
    elif (p/'val_metrics.json').exists():lines.append('Frozen validation setting '+fr['selected']+' compared with historical F1 77.96%.')
if not (p/'val_label_reads.jsonl').exists():ledger['val_mask_row_reads']=0
(p/'label_ledger.json').write_text(json.dumps(ledger,indent=2))
lines+=['','## Label use and limits','',str(ledger)+'. Each scoring header and each physical row is logged with offsets and hashes in the split-specific label_reads.jsonl. Prediction seals include image and feature hashes. Training mask use is restricted to scoring and the declared setting selection.','', 'UNVERIFIED: external cohort performance and the exact conditioning of the failed Gate R2 systems.']
if not (p/'train_metrics.json').exists():lines.append('Train16 scores, comparisons, gate decision and conditional validation eligibility are pending.')
manifest={q.name:sha(q) for q in sorted(p.iterdir()) if q.is_file() and q.suffix in ['.py','.md','.json','.jsonl','.sha256'] and q.name not in ['manifest.json','REPORT.md','MANIFEST.sha256','status.json']}
(p/'manifest.json').write_text(json.dumps(manifest,indent=2))
lines+=['','Evidence manifest SHA-256: '+sha(p/'manifest.json')]
(p/'REPORT.md').write_text('\n'.join(lines)+'\n')
(p/'MANIFEST.sha256').write_text(sha(p/'manifest.json')+'  manifest.json\n'+sha(p/'REPORT.md')+'  REPORT.md\n')
