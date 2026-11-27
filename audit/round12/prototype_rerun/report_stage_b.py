"""Finalize evidence from sealed predictions, logged mask reads and reduced counts."""
from common import *
import csv,collections,difflib
guard(True)
cv=read(OUT/'cv_results.json');pairs=read(OUT/'paired_CT.json')
groups=read(OUT/'predictions/groups.json');fits=read(OUT/'prototype_predictions/groups.json')
proof=read(OUT/'STAGE_A_VERIFICATION.json');receipt=read(OUT/'STAGE_B_INTEGRITY_PASS.json')
assert sha(OUT/'DECLARED.md')==proof['declaration_sha256'] and sha(OUT/'DECLARED_AMENDMENT.md')==proof['amendment_sha256']
def logs(name):return [json.loads(l) for l in (OUT/name).read_text().splitlines()]
integ=logs('mask_integrity_opens.jsonl');score=logs('mask_score_opens.jsonl')
assert len({e['path'] for e in score})==len(integ)==len(score)==3333
assert [(e['path'],e['sample']) for e in score]==[(e['path'],e['sample']) for e in integ]
byseq=collections.Counter(e['sequence'] for e in score)
val=collections.Counter(e['patient'] for e in score if e['sequence']=='CT' and e['patient'] in ('5','6','8','30'))
ledger=dict(stage_a_label_opens=0,stage_a_seal=receipt['seal_sha256'],user_report='User made the 32 files available offline through the Drive app outside the task. No contents were inspected during download.',additional_observed_action='On user instruction, maintenance also issued Drive materialization requests after the Stage A seal. The receipt records zero mask opens/hashes during that action. Which request supplied the bytes is unverified.',stat_only_pending_paths=32,integrity_opens=len(integ),scoring_opens=len(score),unique_masks=len(score),scoring_opens_by_sequence=byseq,ct_historical_validation_opened_for_nested_cv=val,scoring_started=score[0]['utc'],integrity_started=integ[0]['utc'],events=['mask_integrity_opens.jsonl','mask_score_opens.jsonl'],scope='Per patient and slice, full path, UTC and purpose in the two event logs. All four historical CT validation patients participate in five-fold calibration/scoring. No new predictions, external cases or label-based prototype fits.')
dump(OUT/'LABEL_USE_LEDGER.json',ledger)
ref={'CT':[1,.4],'T1DUAL':[1,.5],'T2SPIR':[.5,.4]}
settings={s:(v['base']['all20'] if v['base']['adopt'] else ref[s]) for s,v in cv.items()}
# Cross-check the original arms only after completing fresh scoring and selection.
old=read(OUT.parent/'cv_results.json');maxerr=max(float(np.max(np.abs(np.array(v['oof'])-old[s][a]['oof']))) for s,arms in cv.items() for a,v in arms.items() if not a.startswith('P-'))
with (OUT/'oof_patient_scores.csv').open() as f: oof=list(csv.DictReader(f))
with (OUT/'native_patient_scores.csv').open() as f: native=list(csv.DictReader(f))
lookup={(r['sequence'],r['arm'],r['fit'],float(r['scale']),float(r['tau']),r['patient'],r['organ']):r for r in native}
for r in oof:
    n=lookup[(r['sequence'],r['arm'],r['fold'] if r['arm'].startswith('P-') else r['fit_scope'],float(r['scale']),float(r['tau']),r['patient'],r['organ'])]
    tp,fp,fn=[int(n[k]) for k in ('TP','FP','FN')]
    assert abs(100*tp/(tp+fp+fn)-float(r['IoU_pct']))<1e-10 and abs(200*tp/(2*tp+fp+fn)-float(r['Dice_pct']))<1e-10
assert len(oof)==280 and len(lookup)==len(native)
dump(OUT/'FINAL_CHECKS.json',dict(OOF_rows_recomputed_from_counts=len(oof),patient_grid_rows=len(native),largest_old_arm_OOF_difference_percentage_points=maxerr,Stage_A_seal=receipt['seal_sha256'],declarations_unchanged=True))
def cell(p):return f'{p[0]:g}/{p[1]:g}'
def flag(e):return ','.join(k for k,b in zip(['scale','threshold'],e) if b) or 'interior'
def fmt(v):return f'{v:.3f}'
def plus(x):return f'{np.mean(x):.3f} ± {np.std(x,ddof=1):.3f}'
def contrast(v,ci):return f'{v:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]'
lines=['# Round 12 · native scoring of the sealed prototype rerun','',
'Both CT prototype arms improve on the corresponding K8 comparison under the declared protocols. P uses fold-local teachers and prototypes, whereas K8 uses all 20 patients’ images for fitting and naming. The paired difference therefore includes the change in fit scope. Only T1 meets the separate dense-base freeze criterion.','',
'All results are exploratory. All patients informed earlier choices. Label-free inference with label-assisted development choices. D2’s teacher threshold of 0.30 was selected on historical train16 labels.','',
'## Matched CT calibration','',
'All 20 patients and 2,341 slices are included unconditionally. Scores pool native pixels within each patient, then give patients equal weight. Values are percentages with sample SD. Each threshold was selected on the other 16 patients.','',
'| Arm | Fitting scope | OOF liver IoU ± SD | OOF liver Dice ± SD | Thresholds in folds 1–5 | N3 abstained fits / patients / slices |','|---|---|---:|---:|---|---|']
for a,x in cv['CT'].items():
    scores=np.asarray(x['oof'])[:,0]; thresholds=', '.join(f'{p[1]:.2f}'+(' (edge)' if e[1] else '') for p,e in zip(x['selected'],x['edges']))
    n=groups['CT']['N3'].get(a)
    abst='n/a' if n is None else f"{n['fit_abstentions']}/1 · {n['abstained_patients']}/20 · {n['abstained_slices']}/2341"
    if a.startswith('P-'):
        b=x['n3_abstentions'];abst=f'{b[0]}/5 · {b[1]}/20 · {b[2]}/2341'
    lines.append(f"| {a} | {x['scope']} | {plus(scores[:,0])} | {plus(scores[:,1])} | {thresholds} | {abst} |")
lines+=['','All ten P fits produced a liver prototype. P-V12 fold 3 selected the lower threshold edge. Empty outputs from an accepted fit remain in the estimate.','',
'| Paired OOF contrast | Δ IoU [99% CI] | Δ Dice [99% CI] |','|---|---:|---:|']
for d in pairs:lines.append(f"| {d['a']} minus {d['b']} | {contrast(d['mean'][0],d['ci99'][0])} | {contrast(d['mean'][1],d['ci99'][1])} |")
lines+=['','Both same-feature P-minus-K8 liver IoU intervals have lower bounds above zero. The protocol declares no P adoption decision. Paired patient percentile bootstrap, 10,000 resamples, seed 20261015, no multiplicity correction.','',
'## Dense-base freeze gate','',
'| Sequence | V3.1 scale/τ | OOF tuned IoU ± SD | Gain [99% CI] | Fold choices (scale/τ, edge) | All-20 choice (edge) | Folds differ /5 | Frozen scale/τ |','|---|---|---:|---:|---|---|---:|---|']
for s,arms in cv.items():
    x=arms['base'];v=np.array(x['oof'])[:,:,0].mean(1);choices=', '.join(cell(c)+' '+flag(e) for c,e in zip(x['selected'],x['edges']))
    lines.append(f"| {s} | {cell(ref[s])} | {plus(v)} | {contrast(x['gain'],x['ci99'])} | {choices} | {cell(x['all20'])} {flag(x['all20_edges'])} | {x['folds_differ']} | {cell(settings[s])} |")
lines+=['','Adoption requires ≥2.0 points improvement, lower 99% bound above zero and fewer than three fold choices differing from the all-20 setting. Only dense base at 448 is exported. CT 0.40 was on the Round 9 grid edge. This was its first bracketed test. No grids were extended. MRI averages the four patient-pooled organ IoUs equally.','',
'| MRI sequence | Organ | OOF IoU ± SD | OOF Dice ± SD |','|---|---|---:|---:|']
for s in ['T1DUAL','T2SPIR']:
    v=np.array(cv[s]['base']['oof'])
    for k,o in enumerate(groups[s]['organs']):lines.append(f'| {s} | {o} | {plus(v[:,k,0])} | {plus(v[:,k,1])} |')
    lines.append(f'| {s} | Four-organ mean | {plus(v[:,:,0].mean(1))} | {plus(v[:,:,1].mean(1))} |')
lines+=['','## Grid scores','',
'Original arms use in-sample means across the 20 patients. P grid objectives below use only each fit’s 16 training patients. Raw pooled counts and IoU/Dice for every patient, organ, fit and cell are in native_patient_scores.csv. The actual held-out rows with fold and selected setting are in oof_patient_scores.csv.','',
'| Sequence | Arm | Scale/τ | Patient-mean IoU | Patient-mean Dice |','|---|---|---|---:|---:|']
for s,arms in cv.items():
    for a,x in arms.items():
        for row in x.get('grid_scores',[]):
            i,d=np.array(row['organ_metrics']).mean(0);lines.append(f"| {s} | {a} | {cell([row['scale'],row['tau']])} | {i:.3f} | {d:.3f} |")
lines+=['','| CT prototype arm | Training fold complement | τ .50 | .40 | .30 | .25 | .20 | .15 |','|---|---:|---:|---:|---:|---:|---:|---:|']
for a in ['P-B12','P-V12']:
    for n,v in enumerate(cv['CT'][a]['fit_grid_mean_iou'],1):lines.append('| '+a+' | '+str(n)+' | '+' | '.join(map(fmt,v))+' |')
lines+=['','## Label use and integrity','',
'Filesystem flags confirmed 32/32 pending masks local before opening any. All 26,838 sealed prediction and evidence files verified. All 3,333 scoring masks matched the archived SHA-256 values. Stage A had zero mask opens. The user reports making these files available offline through Drive. The earlier maintenance receipt separately records task-initiated Drive download requests with zero content opens.','',
f"Stage B opened each mask once for integrity and once for scoring. Scoring reads were CT {byseq['CT']}, T1 {byseq['T1DUAL']} and T2 {byseq['T2SPIR']}. Historical CT validation patients 5, 6, 8 and 30 were explicitly opened for nested CV ("+', '.join(f'{p}: {val[p]} slices' for p in ['5','6','8','30'])+'). Every open is listed by patient, slice, path and purpose in mask_integrity_opens.jsonl and mask_score_opens.jsonl. See LABEL_USE_LEDGER.json.','',
f'The final audit independently recalculated all {len(oof)} held-out organ rows from pooled counts. The largest absolute difference from the previously scored original arms was {maxerr:g} percentage points. No predictions were generated in Stage B. The earlier EAGLE closure and historical CT access ledger are linked through FINAL_MANIFEST.json.','',
'## UNVERIFIED','',
'External generalization, independent remote backup, and unlogged historical label use remain unverified. The matched comparisons cannot separate prototype readout from fold-local teacher fitting. All data here are development data. External data stayed locked.']
if any(settings[s]!=ref[s] for s in settings):
    previous=(ROOT/'audit/round9/FROZEN_V31.md').read_text()
    first=previous.index('## Gate-selected settings');end=previous.index('## Preprocessing',first)
    freeze='## Round 12 frozen settings\n\n| Sequence | Scale multiplier | Threshold |\n|---|---:|---:|\n'+''.join(f'| {s} | {p[0]:g} | {p[1]:g} |\n' for s,p in settings.items())+'\nBase448 only. All 20 patients informed development. See ROUND12.md and cv_results.json for the amended adoption test and paired intervals.\n\n'
    v=(previous[:first]+freeze+previous[end:]).replace('# FROZEN V3.1 —','# FROZEN V3.2 —',1).replace('Five patient folds use seed','Historical Round 9 rule (superseded for setting selection by the hashed Round 12 protocol and amendment). Five patient folds use seed')
    (OUT/'FROZEN_V32.md').write_text(v)
    (OUT/'FROZEN_V32.diff').write_text(''.join(difflib.unified_diff(previous.splitlines(True),v.splitlines(True),'FROZEN_V31.md','FROZEN_V32.md')))
    (OUT/'FROZEN_V32.sha256').write_text(sha(OUT/'FROZEN_V32.md')+'  FROZEN_V32.md\n')
    freezej=read(OUT.parent/'FROZEN_V32.json')
    for s,p in settings.items():assert [freezej['settings'][s][k] for k in ['scale_multiplier','threshold']]==p
    freezej.update(stageA_seal_sha256=proof['seal_sha256'],amendment_sha256=proof['amendment_sha256'])
    dump(OUT/'FROZEN_V32.json',freezej)
    lines+=['',f"FROZEN_V32.md SHA-256: {sha(OUT/'FROZEN_V32.md')}. The recipe matches the earlier Round 12 freeze byte for byte." if sha(OUT/'FROZEN_V32.md')==sha(OUT.parent/'FROZEN_V32.md') else 'Updated freeze in FROZEN_V32.md.']
(OUT/'ROUND12.md').write_text('\n'.join(lines)+'\n')
