from helpers import *
R=guard();d=read(OUT/'diagnostics.json');pr=read(BASE/'scores.json');probe=read(OUT/'probe_scores.json');norm=read(OUT/'normalization/scores.json');summary=[]
for seq in ('T1DUAL','T2SPIR'):
 for o in ORGANS[:4]:
  a=next(x for x in d if (x['sequence'],x['scope'],x['k'],x['seed'],x['organ'])==(seq,'transductive',8,0,o));b=next(x for x in pr if (x['sequence'],x['scope'],x['k'],x['seed'],x['organ'],x['scale'],x['method'])==(seq,'transductive',8,0,o,'native','soft_f1'));c=next(x for x in probe if (x['sequence'],x['organ'],x['scale'])==(seq,o,'native'))
  summary.append(dict(sequence=seq,organ=o,N3=b['summary'],oracle=a['optimal']['f1']['summary'],probe=c['summary'],majority=a['majority']['clusters'],optimal=a['optimal']['clusters'],best_single=a['best_single']))
dump(OUT/'main_summary.json',summary)
# Verify original seal and new normalization seal, without modifying either.
for folder in (BASE,OUT/'normalization'):
 v=read(folder/'stageA_manifest.json')
 for name,h in v['outputs'].items():assert sha(folder/name)==h,name
 source_dir=folder if folder==BASE else OUT
 for name,h in v['scripts'].items():assert sha(source_dir/name)==h,name
# Check all reported F1/probe/normalization counts and statistics independently.
check=[]
for row in d:
 for method in ('majority','optimal'):check.append(row[method]['f1'])
check+=probe+norm
for v in check:
 for r in v['patients']:
  tp,fp,fn,tn=r['counts'];assert abs(r['iou']-tp/max(1,tp+fp+fn))<1e-12;assert abs(r['dice']-2*tp/max(1,2*tp+fp+fn))<1e-12
 for metric in ('iou','dice'):
  a=np.array([r[metric] for r in v['patients']]);assert abs(v['summary'][metric]['mean']-a.mean())<1e-12;assert abs(v['summary'][metric]['std']-a.std(ddof=1))<1e-12
for seq in ('T1DUAL','T2SPIR'):
 folds=read(OUT/f'probe_{seq}_folds.json');flat=sum(folds,[]);assert len(flat)==20 and len(set(flat))==20 and all(len(f)==4 for f in folds)
 ledger=read(OUT/'normalization'/seq/'stageA_ledger.json');assert not ledger['blocked'];assert not any('/Ground/' in s or 'phase0_label' in s for s in ledger['reads'])
coverage=read(OUT/'crop_coverage.json');crop=[]
for seq in ('T1DUAL','T2SPIR'):
 for o in ORGANS:
  rr=[r for r in coverage if r['sequence']==seq and r['organ']==o];crop.append(dict(sequence=seq,organ=o,coverage=sum(r['inside'] for r in rr)/sum(r['total'] for r in rr)))
dump(OUT/'crop_summary.json',crop)
verdict='''
## Verdict

**Liver information exists in the frozen features, but the unsupervised partition and naming do not reliably recover it.** In the predeclared K8 seed0 transductive comparison, the IoU-optimal label subset selects the same liver cluster as N3 in both sequences: F1 IoU remains 40.21% T1 and 42.64% T2. Thus those two runs are not primarily failing because the liver cluster was misnamed. Patient-fold linear probes reach 74.37% T1 and 64.29% T2 liver IoU under the same refinement. This is supervised diagnostic evidence of headroom, not a label-free performance claim or a guaranteed upper bound (main_summary.json).

**Naming nevertheless causes additional all-zero runs.** For example, T1 K16 seed0 N1 picks cluster15, N2 picks9, N3 abstains; the label-optimal subset [5,15] yields 42.89% F1 liver IoU. N2's fixed geometry and N1 text similarity can disagree even when liver-related clusters exist. Top3 ranks and every reason are retained, not corrected (diagnostics.json).

**Kidney and spleen failures extend beyond naming.** Even label-optimal K8 seed0 subsets yield T1 F1 IoU 2.90% right kidney, 2.91% left kidney, 5.88% spleen; T2 4.22%, 2.31%, 0.67%. These clusters mix the organs with extensive other anatomy. The fixed probe improves some organs but remains weak for kidneys; this cannot prove that the features contain no kidney information, because probe class imbalance, threshold and refinement are not exhaustively tested. No alternatives were tried (main_summary.json, probe_scores.json).

**T2 preprocessing is a material limitation.** The original crop includes 91.94% of liver, 67.89% of right-kidney, 53.08% of left-kidney and 67.54% of spleen pixels across the cohort, versus100% for these T1 organs. Missing pixels never enter the feature grid. Per-patient normalization raises T2 N3 liver F1 IoU to54.47–55.39% across seeds from42.64–43.91%, but T1 becomes34.69–34.75%, below its two non-abstaining primary seeds. Kidney/spleen N3 abstentions remain. This exploratory result supports normalization sensitivity; it does not justify changing the sealed baseline (crop_summary.json; normalization/scores.json).

**Patient-specific failures are real, but no single size/intensity/count explanation is established.** T1 seed0's lowest liver IoUs are patient8 5.62%,13 8.55%,32 8.92%, spanning256/288 matrices and raw body means138.31–429.43. T2 patient15 has0% without N3 abstention; patient8 has18.79%. T1 size-group means are39.56% (256) and41.42% (288); T2 means40.04% (256),18.79% (288, one patient),52.23% (320). Slice-count Spearman correlations are−0.329/−0.257 for T1/T2; raw body mean correlations0.074/0.224. These are small-cohort descriptive associations, not evidence that matrix size or a specific intensity range caused failure (patient_liver.json, associations.json).

Both eight-slice figures were visually checked. Oracle organ masks can overlap because each organ is diagnosed independently; where contours coincide a later color can cover an earlier one. In particular, T2's oracle spleen and liver can select the same cluster. This is a diagnostic of poor separation, not an exclusive multiclass segmentation. All original sealed files and script hashes, and all new normalization seals, verified unchanged. The original protocol was not amended. Only the explicitly authorized diagnostic probe received gradient fitting; no backbone/head or network was retrained.
'''
with (OUT/'DIAGNOSE.md').open('a') as f:f.write(verdict)
dump(OUT/'verification.json',dict(timestamp=stamp(),original_seal_unchanged=True,normalization_seal_verified=True,metric_groups_checked=len(check),probe_patient_folds_disjoint=True,normalization_stageA_mask_reads=0,diagnostic_rows=len(d),probe_rows=len(probe),normalization_rows=len(norm),report_sha256=sha(OUT/'DIAGNOSE.md')))
for r in summary:
 print(r['sequence'],r['organ'],*[f"{100*r[m]['iou']['mean']:.2f}/{100*r[m]['dice']['mean']:.2f}" for m in ('N3','oracle','probe')])
