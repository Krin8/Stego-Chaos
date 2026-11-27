from pathlib import Path
import json,hashlib
import numpy as np
O=Path(__file__).resolve().parent;read=lambda n:json.loads((O/n).read_text());S=read('scores.json');D=read('naming_diagnostics.json');G=read('grid_ceilings.json');T=read('tokens_per_organ.json');R=read('retention.json')
orgs=['liver','right_kidney','left_kidney','spleen'];arms=['original_crop_all','original_crop_body','full_frame_all','full_frame_body'];seqs=['T1DUAL','T2SPIR'];rules=['N1','N2','N3']
def find(a,**kw):return [r for r in a if all(r[k]==v for k,v in kw.items())]
def tab(h,rows):return '\n'.join(['| '+' | '.join(h)+' |','|'+'|'.join(['---']*len(h))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rows])
def fmt(v):return f'{100*v:.2f}'
summary=[]
for seq in seqs:
 for arm in arms+(['repair_full_body'] if seq=='T2SPIR' else []):
  for k in [8,16]:
   for rule in rules:
    for organ in orgs+['kidney']:
     for method in ['hard','soft_f1']:
      for scale in ['native','224']:
       rr=find(S,sequence=seq,arm=arm,k=k,rule=rule,organ=organ,method=method,scale=scale);assert len(rr)==3
       patients=[]
       for pid in [p['patient'] for p in rr[0]['patients']]:patients.append(dict(patient=pid,**{m:float(np.mean([next(p[m] for p in r['patients'] if p['patient']==pid) for r in rr])) for m in ['iou','dice']}))
       z=dict(sequence=seq,arm=arm,k=k,rule=rule,organ=organ,method=method,scale=scale,selections=[r['selected'] for r in rr],abstentions=sum(r['abstained'] for r in rr),patients=patients)
       for m in ['iou','dice']:
        x=np.array([r['summary'][m]['mean'] for r in rr]);v=np.array([p[m] for p in patients]);z[m]=dict(mean=float(x.mean()),seed_sd=float(x.std(ddof=1)),patient_sd=float(v.std(ddof=1)),patient_min=float(v.min()),patient_max=float(v.max()))
       summary.append(z)
(O/'summary.json').write_text(json.dumps(summary,indent=2))
def score(seq,arm,k,rule,o,m='iou'):return find(summary,sequence=seq,arm=arm,k=k,rule=rule,organ=o,method='soft_f1',scale='native')[0][m]['mean']
factorial=[]
for seq in seqs:
 for k in [8,16]:
  for rule in rules:
   for o in orgs:
    vals={a:score(seq,a,k,rule,o) for a in arms};ca,cb,fa,fb=[vals[a] for a in arms];factorial.append(dict(sequence=seq,k=k,rule=rule,organ=o,cells=vals,frame_effect_all=fa-ca,frame_effect_body=fb-cb,body_effect_crop=cb-ca,body_effect_full=fb-fa,interaction=(fb-cb)-(fa-ca)))
(O/'factorial.json').write_text(json.dumps(factorial,indent=2))
namingsummary=[]
for seq in seqs:
 for arm in arms+(['repair_full_body'] if seq=='T2SPIR' else []):
  for k in [8,16]:
   for o in ['liver','spleen','kidney']:
    for rule in rules:
     rr=find(D,sequence=seq,arm=arm,k=k,organ=o,rule=rule);assert len(rr)==3
     namingsummary.append(dict(sequence=seq,arm=arm,k=k,organ=o,rule=rule,selections=[r['selected'] for r in rr],**{key:sum(r[key] for r in rr) for key in ['abstained','in_majority','equals_majority','equals_optimal']},majority_available=sum(r['majority_choice'] is not None for r in rr)))
for r in namingsummary:r.update(abstention_rate=r['abstained']/3,majority_match_rate=r['equals_majority']/3,optimal_match_rate=r['equals_optimal']/3)
(O/'naming_summary.json').write_text(json.dumps(namingsummary,indent=2))
tokensummary=[]
for seq in seqs:
 for frame in ['original_crop','full_frame']:
  for o in orgs+['kidney']:
   rr=find(T,sequence=seq,frame=frame,organ=o);g=find(G,sequence=seq,frame=frame,organ=o)[0];z=dict(sequence=seq,frame=frame,organ=o,grid=g['summary'])
   for mode in ['all_slices','organ_present_slices_mean']:z[mode]={m:float(np.mean([r[mode][m] for r in rr if r[mode][m] is not None])) for m in ['majority','occupied','equivalent']}
   z['cohort_all_slice_mean']={m:float(sum(r['all_slices'][m]*r['slices'] for r in rr)/sum(r['slices'] for r in rr)) for m in ['majority','occupied','equivalent']}
   z['cohort_present_slice_mean']={m:float(sum((r['organ_present_slices_mean'][m] or 0)*r['organ_present_slices'] for r in rr)/sum(r['organ_present_slices'] for r in rr)) for m in ['majority','occupied','equivalent']}
   tokensummary.append(z)
(O/'token_summary.json').write_text(json.dumps(tokensummary,indent=2))
retentionsummary=[]
for o in orgs+['kidney']:
 rr=find(R,organ=o);total=sum(r['organ_pixels'] for r in rr);retentionsummary.append(dict(organ=o,organ_pixels=total,**{k:sum(r[k] for r in rr)/total for k in ['old_body_pixels','new_body_pixels','old_eligible_pixels','new_eligible_pixels']}))
(O/'retention_summary.json').write_text(json.dumps(retentionsummary,indent=2))
lines=['# MRI round 3: factorial attribution, body-mask repair and naming','All 20 MRI patients per sequence have previously informed development choices. All results are exploratory, transductive and evaluated on that same cohort. Labels were closed during image-only mask inspection, fitting, naming and prediction. The fixed rule was judged before retention/scoring. No neural training, downloads or source edits. Sealed previous results remain unchanged.',
'## Protocol and evidence','Rules: [DECLARED.md](DECLARED.md). Image-only decision: [MASK_DECISION.json](MASK_DECISION.json). StageA manifest SHA256: `'+hashlib.sha256((O/'stageA_manifest.json').read_bytes()).hexdigest()+'`. `stage_a.py` produces/reuses frozen features, fits and predictions; `stage_b.py` produces `scores.json`, `confusions.json`, `naming_diagnostics.json`; `diagnostics.py` produces token/grid/retention evidence; `report.py` produces all aggregated JSON and tables in this report. Every number below is computed from these outputs. Per-arm StageA read ledgers and seals preserve provenance. Original outputs are reused only when identical, recorded with file hashes.',
'## Metric convention','Native frame is primary;224secondary. Pool pixels per patient, then equal-patient mean. Headline tables give mean across the three seed-specific patient means, with sampleSD across seeds explicitly marked. `scores.json` retains every seed/patient confusion count and patient mean/sampleSD/min/max. `summary.json` also provides mean/sampleSD/min/max over seed-averaged patients. Empty abstentions score zero. All percentages in tables are0–100. Background is not included in organ IoU/Dice. Kidney naming uses the combined organ, followed by the unchanged side-component split.',
'## A. 2x2 attribution: native F1, N3','Each cell: IoU / Dice (three-seed mean); square brackets give abstentions out of3. Temperature follows the identical fit-support-based rule, so token-support effects include its automatic recalibration.',
tab(['Sequence','K','Organ']+arms,[[seq,k,o]+[f"{fmt((r:=find(summary,sequence=seq,arm=a,k=k,rule='N3',organ=o,method='soft_f1',scale='native')[0])['iou']['mean'])} / {fmt(r['dice']['mean'])} [{r['abstentions']}/3]" for a in arms] for seq in seqs for k in [8,16] for o in orgs]),
'## Factorial contrasts','IoU percentage-point changes; full minus crop or body minus all at the specified other factor. Interaction=(full-body − crop-body) − (full-all − crop-all). These are fixed-pipeline effects, including N3 switches, not isolated proof of representation quality. Naming-only contrasts use identical fits.',
tab(['Sequence','K','Rule','Organ','Frame effect(all)','Frame effect(body)','Body effect(crop)','Body effect(full)','Interaction'],[[r['sequence'],r['k'],r['rule'],r['organ']]+[f"{100*r[key]:+.2f}" for key in ['frame_effect_all','frame_effect_body','body_effect_crop','body_effect_full','interaction']] for r in factorial]),
'## B. Tokens per organ and majority reconstruction','Token counts are equal-patient averages of the per-patient slice means. All-slice means include organ-absent slices; present-only means exclude them. Fractional equivalents=sum of organ fractions across cells; majority cells=fractions>0.5. These are label-derived diagnostics, not method outputs or an absolute ceiling for native-image-guided F1.',
tab(['Sequence','Frame','Organ','Majority tokens/all slices','Majority tokens/present only','Fractional equivalents/all','Fractional equivalents/present','Grid IoU','Grid Dice'],[[r['sequence'],r['frame'],r['organ']]+[f"{r[a][m]:.2f}" for a,m in [('all_slices','majority'),('organ_present_slices_mean','majority'),('all_slices','equivalent'),('organ_present_slices_mean','equivalent')]]+[fmt(r['grid'][m]['mean']) for m in ['iou','dice']] for r in tokensummary]),
'Full per-patient counts, including any-organ cells: `tokens_per_organ.json`; grid patient scores/SD/ranges: `grid_ceilings.json`.',
'## C. Repaired T2 mask','Fixed rule:0.25×256-bin raw-MRI Otsu threshold; native closingdisk5,largest8component,holefill. Per-slice bodypercentiles and body-relative naming are recomputed from the repaired mask. No further rule changes after image-only inspection. Native full-frame coverage remains100%; body/eligible-token retention below pools organ pixels over all patients.',
tab(['Organ','Original body retention%','Repaired body retention%','Original eligible-token coverage%','Repaired eligible-token coverage%'],[[r['organ']]+[fmt(r[k]) for k in ['old_body_pixels','new_body_pixels','old_eligible_pixels','new_eligible_pixels']] for r in retentionsummary]),
'Repair comparison uses full-frame/body-token fits in both columns. Cells are native F1 IoU/Dice, with abstentions/3.',
tab(['K','Rule','Organ','Original mask','Repaired mask'],[[k,rule,o]+[f"{fmt((r:=find(summary,sequence='T2SPIR',arm=a,k=k,rule=rule,organ=o,method='soft_f1',scale='native')[0])['iou']['mean'])} / {fmt(r['dice']['mean'])} [{r['abstentions']}/3]" for a in ['full_frame_body','repair_full_body']] for k in [8,16] for rule in rules for o in orgs]),
'## D. Naming ablation and label-using choice diagnostics','Count columns are out of3 fits. Majority set:strict organ precision>50%. Majority choice:member with most organ pixels; none when the set is empty. Optimal choice:max native raw-single-cluster IoU. Missing/missing does not count as an organ match. Kidney matches refer to the combinedkidney labels. These label-derived choices never produce any predictions or change naming.',
tab(['Sequence','Arm','K','Organ','Rule','Selected seeds0/1/2','Abstention % (n/3)','In majority set','Exact majority choice','Majority available','Exact optimal single'],[[r['sequence'],r['arm'],r['k'],r['organ'],r['rule'],str(r['selections']),f"{100*r['abstention_rate']:.2f}% ({r['abstained']}/3)",r['in_majority'],r['equals_majority'],r['majority_available'],r['equals_optimal']] for r in namingsummary]),
'## Complete seed-mean score table','All declared rules, arms, organs, hard/F1 methods and native/224 scales, including poor results. ± is sampleSD across the three seed means.',
tab(['Sequence','Arm','K','Rule','Method','Scale','Organ','IoU mean±seedSD','Dice mean±seedSD','Abstentions/3'],[[r['sequence'],r['arm'],r['k'],r['rule'],r['method'],r['scale'],r['organ'],f"{fmt(r['iou']['mean'])} ± {fmt(r['iou']['seed_sd'])}",f"{fmt(r['dice']['mean'])} ± {fmt(r['dice']['seed_sd'])}",r['abstentions']] for r in summary]),
'## Per-patient retained evidence','`scores.json` contains every seed and patient’s native/224 hard/F1 counts and scores. `summary.json` contains the per-patient seed averages. `retention.json` and `tokens_per_organ.json` contain patient-level diagnostic values. No patient or failed naming fit is omitted.',
'## Image-only inspection figures','[Patients1–5](figures/image_only_0.png) · [Patients8–15](figures/image_only_1.png) · [Patients19–22](figures/image_only_2.png) · [Patients31–34](figures/image_only_3.png) · [Patients36–39](figures/image_only_4.png) · [Eight fixed slices](figures/image_only_fixed8.png). Orange=original body;cyan=fixed repair. No organ labels were displayed.',
'## Label-use ledger','Image inspection and StageA: no masks/labels/scoring files. StageB: labels for organ scores and majority/optimal naming diagnostics only. Diagnostics: labels for token counts, majority reconstruction and body retention only after the rule was frozen and predictions sealed. Report generation: only saved outputs; no parameter selection. These patients have informed previous choices; this is not an untouched evaluation.'
]
if (O/'INTERPRETATION.md').exists():lines.insert(2,(O/'INTERPRETATION.md').read_text())
(O/'ROUND3.md').write_text('\n\n'.join(lines)+'\n');print('WROTE ROUND3',len(summary),'summary rows')
