from pathlib import Path
import json,hashlib
def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
rows=read('sanity_rows.json');detail=read('solver_detail.json')
patients=sorted(set(r['patient'] for r in rows),key=int)
keys=['soft']+[f'N1_{x}' for x in [.95,.99,.995]]+[f'W{a}_{r}' for a in [1,2,3] for r in [6,10,16]]
ratios={}
for k in keys:
    ratios[k]={}
    for pat in patients:
        rs=[r for r in rows if r['patient']==pat]
        if any(k not in r['area'] for r in rs):v=None
        else:
            n=sum(r['area'][k] for r in rs);d=sum(r['area']['F1'] for r in rs)
            v=n/d if d else 1 if n==0 else 'infinite'
        ratios[k][pat]=v
Path('area_ratios.json').write_text(json.dumps(ratios,indent=2))
Path('label_ledger.json').write_text(json.dumps(dict(stages={'sanity prediction':0,'solver diagnostic':0,'train scoring':0,'validation scoring':0},ground_truth_files_opened=[],note='F1 references are saved pipeline predictions. Input hashes list every native sample used.'),indent=2))
out=['# Gate R2 | stopped before scoring','','The normalized solver preserved plausible liver areas on the eight-slice panel. The random-walker solver returned values outside its declared probability bounds on the first image for every radius and affinity. The required area comparison was therefore unavailable for nine settings on that patient. The arm selection and all cohort scoring were stopped.','','## Native sanity measurements','','| Row | Patient | F1 area (px) | Maximum F1 mask pixel difference | Empty M0 | Semantic min / p05 / median / p95 / max | SD |','|---:|---:|---:|---:|---|---|---:|']
for r in rows:
 s=r['semantic'];out.append(f"|{r['id']}|{r['patient']}|{r['area']['F1']}|{int(r['f1_diff']>0)}|{r['empty_M0']}|"+' / '.join(f'{v:.6f}' for v in s['quantiles'])+f"|{s['sd']:.6f}|")
out+=['','## Per-patient predicted-area ratios on the eight fixed images','','Both empty counts as 1. Values compare total areas within each represented patient. Missing values indicate invalid solver output. Soft threshold is descriptive.','', '| Setting | '+' | '.join('Patient '+str(p) for p in patients)+' |','|---|'+'---:|'*len(patients)]
for k,values in ratios.items():out.append('|'+k+'|'+'|'.join('invalid' if x is None else f'{x:.4f}' for x in values.values())+'|')
out+=['','## Failed Dirichlet checks on train row 0','','| Setting | Unknowns in solved blocks | Minimum | Maximum | Pixels outside tolerance |','|---|---:|---:|---:|---:|']
for k,v in detail.items():out.append(f"|{k}|{v['nodes']}|{v['minimum']:.6g}|{v['maximum']:.6g}|{v['below']+v['above']}|")
out+=['','R1 context: previously measured HU-only diffusion at alpha 0.99 yielded 6,248,527 FN and 31,239 FP pixels. The observed failure was severe loss of predicted foreground at the fixed 0.5 threshold, consistent with score shrinkage. R1 did not rule out scale-preserving graph refinement. Source: ../eagle_r1/REPORT.md.','','Label-use ledger: zero train or validation ground-truth file opens. The eight native F1 masks used for parity and area ratios were sealed predictions. Input identities: input_hashes.json. Full numerical measurements: sanity_rows.json, solver_detail.json and area_ratios.json.','','UNVERIFIED: R2 patient-level segmentation performance (including the soft-only reference), paired differences and CIs, error anatomy, worst slices, full-cohort runtime, whether W2/W3 improve over W1, and advancement. Equal areas alone do not establish pixelwise equality. The measurements establish invalid solver output on one slice; the exact conditioning of those systems was not measured.']
manifest={q.name:sha(q) for q in sorted(Path('.').iterdir()) if q.is_file() and q.name not in ['REPORT.md','manifest.json','MANIFEST.sha256']}
manifest['../eagle_r1/REPORT.md']=sha('../eagle_r1/REPORT.md')
Path('manifest.json').write_text(json.dumps(manifest,indent=2))
out+=['','Evidence manifest SHA-256: '+sha('manifest.json')]
Path('REPORT.md').write_text('\n'.join(out)+'\n')
Path('MANIFEST.sha256').write_text(sha('manifest.json')+'  manifest.json\n'+sha('REPORT.md')+'  REPORT.md\n')
print('N1 ratio range:',min(v for k in ratios if k.startswith('N1') for v in ratios[k].values()),max(v for k in ratios if k.startswith('N1') for v in ratios[k].values()))
