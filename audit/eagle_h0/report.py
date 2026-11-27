from common import *
rows=read(OUT/'fold_results.json');anatomy=read(OUT/'error_anatomy_slices.json');features=read(OUT/'features.json');geo=read(OUT/'geometry.json')
base={r['patient']:r for r in rows if r['feature']=='F0'};noise=[r['liver_iou'] for r in rows if r['feature']=='rand'];assert len(base)==len(noise)==16
summary=[]
for f in ['F0','pos','hu','ctx','nbr1','nbr2','eigV2','eigV5','rand']:
 rr=[r for r in rows if r['feature']==f]
 if not rr:summary.append(dict(feature=f,status='UNVERIFIED/skipped'));continue
 assert len(rr)==16
 s=dict(feature=f,status='measured')
 for m in ['liver_iou','liver_dice','auc','ap']:
  a=[r[m] for r in rr if r[m] is not None];s[m]=dict(mean=float(np.mean(a)),sd=float(np.std(a,ddof=1)),n=len(a))
 deltas=[r['liver_iou']-base[r['patient']]['liver_iou'] for r in rr];s.update(delta_pp=100*float(np.mean(deltas)),improved=sum(x>1e-12 for x in deltas),vs_rand_pp=100*(s['liver_iou']['mean']-np.mean(noise)),not_converged=sum(r['iterations']>=200 or any('converg' in w.lower() for w in r['warnings']) for r in rr))
 s['informative']=f not in ['F0','rand'] and s['delta_pp']>=2 and s['improved']>=12 and s['vs_rand_pp']>=1
 summary.append(s)
dump('summary.json',summary)
lines=['# Gate H0 — CT information audit','', 'Supervised probes are DIAGNOSTICS ONLY. No backbone/head training or validation labels. All patients informed prior development choices.','', '|Features|Patient-pooled IoU % ± SD|Patch AUC ± SD|Patch AP ± SD|Δ vs F0 (pp)|Improved /16|Δ vs random (pp)|Informative|','|---|---:|---:|---:|---:|---:|---:|---|']
for s in summary:
 if s['status']!='measured':lines.append(f"|F0+{s['feature']}|UNVERIFIED/skipped|||||||");continue
 def ms(k,scale=1):return f"{scale*s[k]['mean']:.4f} ± {scale*s[k]['sd']:.4f}"
 lines.append(f"|{s['feature']}|{ms('liver_iou',100)}|{ms('auc')}|{ms('ap')}|{s['delta_pp']:.4f}|{s['improved']}|{s['vs_rand_pp']:.4f}|{s['informative']}|")
passing=[s['feature'] for s in summary if s.get('informative')]
lines+=['','## Decision',', '.join(passing)+' meet the fixed LOPO diagnostic rule. No evidence here establishes a label-free objective can exploit those inputs.' if passing else 'representation-limited, no input found — under this fixed linear-probe screen only. This is not proof of an information-theoretic limit or that a nonlinear/other probe could not do better.','', 'F0 is the requested supervised ceiling estimate for this specific regularized linear readout. LOPO labels are confined to15 fitting patients and1 scoring patient; scaler fits only the sampled fitting rows. The background downsampling changes training prevalence; probabilities are not prior-corrected and the threshold is fixed. The diagnostic ceiling is not a theorem about all information in these representations.','', '## Per-patient results and paired deltas','', '|Feature|Patient|IoU %|Dice %|Patch AUC|Patch AP|Δ IoU vs F0 (pp)|Iterations|','|---|---|---:|---:|---:|---:|---:|---:|']
for r in rows:lines.append(f"|{r['feature']}|{r['patient']}|{100*r['liver_iou']:.4f}|{100*r['liver_dice']:.4f}|{r['auc']}|{r['ap']}|{100*(r['liver_iou']-base[r['patient']]['liver_iou']):.4f}|{r['iterations']}|")
lines+=['','## Error anatomy: frozen K8 hard and F1','',f"Liver-area tertile cutpoints at224: {anatomy['area_cutpoints']}. Strata use GT only for diagnostic reporting. Boundary band is Euclidean distance<=8px to the inner GT contour; empty GT has no boundary band.",'', '|Method|Stratum|Slices|FP band|FP interior|FP band share|FN band|FN interior|FN band share|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
aggregates=[]
for method in ['hard','F1']:
 for kind in ['all','area','z']:
  if kind=='z' and not geo['verified_saved_order']:continue
  for value in ([None] if kind=='all' else range(3)):
   rr=[r for r in anatomy['rows'] if r['method']==method and (kind=='all' or r[kind+'_tertile']==value)]
   totals={k:sum(r[k] for r in rr) for k in ['fp_band','fp_interior','fn_band','fn_interior']};fp=totals['fp_band']+totals['fp_interior'];fn=totals['fn_band']+totals['fn_interior']
   label='all' if kind=='all' else kind+':'+str(value)
   aggregates.append(dict(method=method,stratum=label,slices=len(rr),**totals,fp_band_share=totals['fp_band']/max(1,fp),fn_band_share=totals['fn_band']/max(1,fn)))
   lines.append(f"|{method}|{label}|{len(rr)}|{totals['fp_band']}|{totals['fp_interior']}|{100*totals['fp_band']/max(1,fp):.3f}%|{totals['fn_band']}|{totals['fn_interior']}|{100*totals['fn_band']/max(1,fn):.3f}%|")
dump('error_anatomy_summary.json',aggregates)
lines+=['','## Ordering and feature limits',f"Saved geometry verified: {geo['verified_saved_order']}; DICOM headers independently checked: {geo['local_DICOM_headers_checked']}; unavailable local headers: {geo['unavailable_headers']}. Full positions, per-series index lists and any mismatches: geometry.json. Neighbours use ordinal physical slice order, not filenames; body-relative co-location is not registration.",f"Raw-HU arm available: {features['HU_available']}; skipped reasons: {features['skipped']}.", 'Spectral arms use the explicitly allowed8-channel segment memberships from sealed Gate1H V2_8/V5_4. They are invariant to eigenvector sign but not to per-image cluster-ID permutations; no semantic alignment was introduced. Their failure would not rule out useful eigeninformation in another representation. V5 uses8 memberships from its original4-eigenvector cue, not8 raw eigenvectors.', '', '## Convergence / UNVERIFIED']
for s in summary:
 if s['status']=='measured':lines.append(f"- {s['feature']}: {s['not_converged']} /16 folds with convergence warning or iteration cap; warnings and seconds in fold_results.json. No post-score extension or tuning.")
lines+=['- Results cannot establish an unsupervised loss, external generalization or a true representational upper bound. Validation stays closed.','- Any skipped raw-HU/ordering inputs remain UNVERIFIED; no clipped-data replacement.','', '## Provenance and label ledger','Producer: run.py; summary/anatomy aggregation: report.py. Prediction arrays and coefficients are diagnostics in <feature>_patient<id>.npz. Source/cache hashes in run_provenance.json; feature hashes in features.json; label header/row hashes and uses in label_ledger.json. No validation rows, no whole-label-container hashing. Declaration hash/timestamp: declaration_seal.json. End-to-end completion: completed.json.']
(OUT/'REPORT.md').write_text('\n'.join(lines)+'\n')
dump('decision.json',dict(informative=passing,validation_labels_opened=0))
print('REPORT COMPLETE',passing,flush=True)
