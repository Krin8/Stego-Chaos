from pathlib import Path
import json,hashlib,datetime,sys,csv
import numpy as np
P=Path(__file__).resolve().parent;RUN=P/'amended'
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(p,s):
 with Path(p).open('x') as f:f.write(s)
def table(headers,rows):return '| '+' | '.join(headers)+' |\n| '+' | '.join(['---']*len(headers))+' |\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rows)+'\n'
def fmt(s):return f"{s['mean']:.3f} ± {s['sd']:.3f} [{s['min']:.3f}, {s['max']:.3f}]"
def cf(d):return f"{d['gain_points']:+.3f} [{d['ci99'][0]:+.3f}, {d['ci99'][1]:+.3f}]"+(' includes 0' if d['includes_zero'] else '')
f=read(P/'FROZEN_V31.json');cv=read(RUN/'NESTED_CV.json')
if sys.argv[1]=='freeze':
 text='''# FROZEN V3.1 — base448

**Label-free inference with label-assisted development choices.** These development patients were used repeatedly. All reported development estimates are exploratory. No external evaluation has been run. No gradient training, no STEGO head, no KMeans or cluster naming is used by this dense-map candidate.

Only the base448 mode is the exported pipeline. Shift is evaluated as a diagnostic at default and frozen settings; it is not selected as the exported pipeline. One setting per sequence, shared by its organs.

## Gate-selected settings
'''
 text+=table(['Sequence','Scale multiplier','Threshold','Tuning adopted','All20 choice','Disagreeing folds','OOF gain [99% CI]'],[[seq,s['scale_multiplier'],s['threshold'],s['adopted_tuning'],cv[seq]['all20_selected'],cv[seq]['folds_differing_from_all20'],cf(cv[seq]['gate'])] for seq,s in f['settings'].items()])
 text+='\n'+(P/'CONTRACT_RECIPE.md').read_text()+'\n'
 text+=f"\nMachine-readable contract SHA256 `{sha(P/'FROZEN_V31.json')}`; Stage A seal `{sha(P/'STAGE_A_SEAL_AMENDED.json')}`.\n"
 for seq,vs in f['prompts'].items():
  for v,ps in vs.items():text+=f'\n## {seq}/{v} verbatim\n\n'+'\n'.join('- '+p for p in ps)+'\n'
 write(P/'FROZEN_V31.md',text)
 write(P/'FROZEN_V31_HASH.json',json.dumps(dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),markdown_sha256=sha(P/'FROZEN_V31.md'),json_sha256=sha(P/'FROZEN_V31.json')),indent=2))
 root=P.parents[1];rr=read(RUN/'CT_448/records.json');imgs=[dict(sample_id=rr[0]['sample_id'],patient=rr[0]['patient'],sequence='CT',dicom=rr[0]['dicom'])]
 for seq in ['T1DUAL','T2SPIR']:
  r=read(RUN/(seq+'_448')/'records.json')[0];imgs.append(dict(sample_id=r['sample_id'],patient=r['patient_id'],sequence=seq,dicom=r['dicom']))
 write(P/'DRY_RUN_IMAGES.json',json.dumps(dict(schema=1,images=imgs,orientation_confirmed_patient_right_image_left=False,native_geometry_verified=False,licence_permission_confirmed=False,purpose='localimagepathschemaonly; no pixels; noexternaldata'),indent=2))
 print('FROZEN_CONTRACT_WRITTEN');sys.exit(0)
rows=read(RUN/'PATIENT_RESULTS.json');comp=read(RUN/'COMPARISONS.json');grid=read(RUN/'GRID_SUMMARY.json');fail=read(RUN/'FAILURE_ANALYSIS.json');km=read(RUN/'KMEANS_CHECK.json')
with (P/'PER_PATIENT.csv').open('x',newline='') as out:
 w=csv.DictWriter(out,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
text='''# Round9 — V3.1 development freeze

**Label-free inference with label-assisted development choices.** All patients informed earlier choices; every development number here is exploratory. Only a later untouched external evaluation can provide an unbiased external estimate. No external data were accessed. No training, installs, downloads or earlier-artifact modifications.

## Nested CV versus in-sample estimates (native F1, IoU points)
Pixels are pooled within each patient, then patient IoUs are averaged equally; MRI averages exactly four organs, while CT uses liver only. Five outer patient folds use seed 20261015 and nine candidate settings. Inner selection uses only the other 16 patients. SD is across patient objective values. CT224 has no independent selection.
'''
text+=table(['Sequence','OOF default mean±SD[min,max]','OOF tuned','In-sample all20selected','OOF tuned-default[99%CI]','Folds differ','Freeze'],[[seq,fmt(v['default_objective']),fmt(v['outer_objective']),fmt(v['in_sample_selected_objective']),cf(v['gate']),v['folds_differing_from_all20'],str(v['frozen'])] for seq,v in cv.items()])
text+='Gate:adopt tuning only ifgain>=2.0points,lower99%CI>0,and<3foldchoices differfromall20choice. Patientbootstrap10000resamples,seed20261015. Tiesclosest1/.5 byManhattan gridsteps,thenhigher scale,thenhigherthreshold. No multiplicity correction. TheseOOF estimatesaddressselectionwithinthisround,not earlierdevelopmentleakage.\n\n'
text+=table(['Sequence','Fold','Outer patients','Selected scale/threshold','Inner objective%'],[[seq,q['fold'],','.join(q['test']),f"{q['scale_multiplier']:g}/{q['threshold']:g}",f"{q['train_objective']*100:.3f}"] for seq,v in cv.items() for q in v['folds']])
for seq,v in cv.items():text+=f"{seq}: all20 selection{v['all20_selected']}; anyfoldvariation={v['any_fold_variation']}; instabilityveto={v['instability']}; gatepass={v['gate_pass']}.\n\n"
text+='## Requested methods, native F1\n\nIoU/Dice are percentages: equal-patient mean ± sample SD (ddof=1) [min, max]. CT224 transfers the 448 choice. “Tuned” means the all-20-patient selection (in-sample); “frozen” means the gate-controlled export. Shift uses default or frozen base parameters.\n\n'
selected=[r for r in comp['reported'] if r['kind']=='F1' and r['scale']=='native']
text+=table(['Group','Organ','Arm','IoU','Dice','Mean-slice IoU','ΔIoU vsV3-base[99%CI]'],[[r['group'],r['organ'],r['name'],fmt(r['metrics']['iou']),fmt(r['metrics']['dice']),fmt(r['metrics']['mean_slice_iou']),next((cf(c['metrics']['iou']) for c in comp['contrasts'] if all(c[k]==r[k] for k in ['group','kind','scale','organ','name'])),'reference')] for r in selected])
text+='## Outer per-patient estimates\n\n'
text+=table(['Sequence','Patient','Organ','Fold-selected scale/threshold','TunedIoU/Dice%','DefaultIoU/Dice%'],[[seq,r['patient'],r['organ'],f"{r['selected_scale']:g}/{r['selected_threshold']:g}",f"{r['tuned']['iou']*100:.3f}/{r['tuned']['dice']*100:.3f}",f"{r['default']['iou']*100:.3f}/{r['default']['dice']*100:.3f}"] for seq,v in cv.items() for r in v['oof_organ_rows']])
text+='## Outer-fold per-organ summary (native F1)\n\n'
outer_rows=[]
for seq,v in cv.items():
 for organ in sorted({r['organ'] for r in v['oof_organ_rows']}):
  rs=[r for r in v['oof_organ_rows'] if r['organ']==organ]
  for mode in ['default','tuned']:
   vals=[]
   for field in ['iou','dice']:
    a=100*np.array([r[mode][field] for r in rs]);vals.append(fmt(dict(mean=a.mean(),sd=a.std(ddof=1),min=a.min(),max=a.max())))
   outer_rows.append([seq,organ,mode,*vals])
text+=table(['Sequence','Organ','OOF method','IoU','Dice'],outer_rows)
text+='## KMeans identity audit (CT reference only)\n\n'
text+=table(['Resolution','Seed','SHA256','File'],[[r['resolution'],r['seed'],r['sha256'],r['path']] for r in km if 'seed' in r])
text+=table(['Resolution','Seedpair','Exact arrayequal','Mean/max matchedcenter L2'],[[r['resolution'],str(r['pair']),r['array_equal'],f"{r['matched_centroid_mean_l2']:.9g}/{r['matched_centroid_max_l2']:.9g}"] for r in km if 'pair' in r])
for res in [224,448]:
 records=[r for r in km if r['resolution']==res and 'seed' in r];pairs=[r for r in km if r['resolution']==res and 'pair' in r];unique=len({r['sha256'] for r in records});distinct=all(r['matched_centroid_max_l2']>0 for r in pairs)
 text+=f"CT{res}: {unique} distinct file hashes across three seeds; distinct center sets even after permutation: {distinct}. These are {'distinct numerical fits' if distinct else 'not three demonstrably distinct numerical fits'}.\n\n"
text+='Different digests establish distinct saved arrays; permutation-matched distances distinguish actual center differences from reordering. The fit-identity conclusion uses these arrays and saved fit metadata, not identical rounded scores. No K-means was refitted in Round 9.\n\n## Kidney prompt winners (label-using diagnostic only)\n\n'
text+=table(['Sequence','Trueorgan','Truepixels','Outsideframe','Winningprompt fractions%'],[[r['sequence'],r['organ'],sum(r['counts']),r['outside_frame_pixels'],'; '.join(f'{w}:{p:.2f}' for w,p in zip(r['words'],r['percent']))] for r in fail['kidney_winners']])
text+='Prompt winners come from the inverse-bilinear saved fp16 base-ensemble probabilities, before F1. Outside-frame zeros tie to the first word, liver; these pixels are counted separately. Assigning a whole component by its centroid can misassign a component spanning the midline. No diagnostic changed any setting.\n\nFigures:\n'+''.join('- '+p+'\n' for p in fail['figures'])
text+='\n## All9cells, botharms — in-sample native F1\n\nAll cells are reported: nine per arm. Shift is not independently selected.\n\n'
text+=table(['Group','Organ','Cell','IoU','Dice'],[[r['group'],r['organ'],r['arm'],fmt(r['metrics']['iou']),fmt(r['metrics']['dice'])] for r in grid if r['kind']=='F1' and r['scale']=='native' and r['arm'].startswith(('base_','shift_'))])
text+='## Label-use ledger and deviations\n\nThe original attempt produced partial image-only predictions, center checks and timings before the amendment arrived. Process 77594 was terminated; its files were preserved and excluded. Both stages restarted under the hashed amendment, reusing only verified earlier-round features. No masks or label metadata were read by the Round 9 orchestrator before the seal. Round 8 had an orchestrator deviation: it opened the first 75 lines of phase0_label_records.json (mask paths and organ pixel counts) before its seal, although it opened no raw masks. Its inference subprocesses were label-blind, but overall preparation was not. No choices changed from that access; it is disclosed rather than treating validation as untouched.\n\n'
ledger=[]
for name,path in [('StageA',RUN/'stageA_ledger.json'),('StageBselection/scoring',RUN/'stageB_scoring_ledger.json'),('PartEdiagnostics',RUN/'failure_ledger.json')]:
 d=read(path);reads=d['reads'];lr=[r for r in reads if r['label']];ledger.append(dict(stage=name,tracked_accesses=len(reads),label_accesses=len(lr),unique_label_paths=len({r['path'] for r in lr}),started=d['started'],finished=d['finished']))
text+=table(['Stage','Trackedopens','Labelopens','Unique labelpaths','Started','Finished'],[[d[k] for k in ['stage','tracked_accesses','label_accesses','unique_label_paths','started','finished']] for d in ledger])
text+='Stage B opens labels for 20 CT patients and 20 MRI patients per sequence. Part E uses both MRI sequences for confusion counts and the six specified T1 patients for figures. Exact paths and timestamps are in the JSON read ledgers. Training-fold labels select settings; outer-test labels score held-out predictions; all-20 labels choose the final candidate setting; the freeze gate uses outer-fold scores. Parameter selection is label-assisted.\n\n'
text+='## Artifacts and verification\n\nProducer:stage_a_amended.py(images/features/predictions/KMeanschecks),stage_b_amended.py(scoring/CV/gate),failure_analysis.py(diagnostics),report_amended.py(tables/freeze). Everytablederivesfromamended/PATIENT_RESULTS.json,GRID_SUMMARY.json,NESTED_CV.json,COMPARISONS.json,KMEANS_CHECK.jsonorFAILURE_ANALYSIS.json. FullpatientTP/FP/FNandmetrics inPER_PATIENT.csv;hard/224/mean-sliceandallpairedCIsinJSONandRESULT_TABLES.md.\n\n'
text+=f"DECLARED_AMENDMENT SHA256 `{sha(P/'DECLARED_AMENDMENT.md')}`; StageAseal `{sha(P/'STAGE_A_SEAL_AMENDED.json')}`; FROZEN_V31.md `{sha(P/'FROZEN_V31.md')}`. FinalmanifesthashinFINAL_MANIFEST.sha256 (doesnotselfhashreport).\n\n"
text+='The new runner is external_eval_v31.py; the Round 8 runner is unchanged. The dry run checks only schema and frozen settings: no labels, image pixels or model inference. Evidence: external_dry_run/DRY_RUN.json.\n\n## UNVERIFIED\n\n- DICOM-only external input compatibility, orientation conversion, external cohort, licence, slice policy and minimum sample size.\n- External performance and end-to-end external execution; no external data were accessed.\n- Generalization from repeatedly used development patients; outer CV does not undo earlier choices.\n- Clinical validity and replication in further cohorts.\n- Bootstrap CIs are nominal and uncorrected for multiple arms and organs; 20 patients and five folds provide limited precision.\n'
write(P/'ROUND9.md',text)
full='# Complete comparison and in-sample grid tables\n\nLabel-free inference with label-assisted development choices. All exploratory. Producer:stage_b_amended.py.\n\n'
full+=table(['Group','Kind','Scoring','Organ','Method','IoU','Dice','Mean-sliceIoU','Mean-sliceDice'],[[r['group'],r['kind'],r['scale'],r['organ'],r['name'],*[fmt(r['metrics'][k]) for k in ['iou','dice','mean_slice_iou','mean_slice_dice']]] for r in comp['reported']])
full+=table(['Group','Kind','Scoring','Organ','Method','ΔIoU[99%CI]','ΔDice[99%CI]'],[[r['group'],r['kind'],r['scale'],r['organ'],r['name'],cf(r['metrics']['iou']),cf(r['metrics']['dice'])] for r in comp['contrasts']])
full+=table(['Group','Kind','Scoring','Organ','Cell','IoU','Dice','Mean-sliceIoU','Mean-sliceDice'],[[r['group'],r['kind'],r['scale'],r['organ'],r['arm'],*[fmt(r['metrics'][k]) for k in ['iou','dice','mean_slice_iou','mean_slice_dice']]] for r in grid])
write(P/'RESULT_TABLES.md',full);write(P/'LABEL_USE_LEDGER.json',json.dumps(ledger,indent=2));print('REPORT_WRITTEN',flush=True)
