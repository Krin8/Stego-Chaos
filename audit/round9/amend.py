from pathlib import Path
import json,hashlib,datetime,ast
import numpy as np
from sklearn.model_selection import KFold
P=Path(__file__).resolve().parent;root=P.parents[1]
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def read(p):return json.loads(p.read_text())
folds={}
for seq in ['CT','T1DUAL','T2SPIR']:
 rr=read(root/('audit/round7/records.json' if seq=='CT' else f'audit/round6_mri/{seq}/records.json'));ids=sorted({str(r.get('patient_id',r.get('patient'))) for r in rr},key=int)
 folds[seq]=[dict(fold=j+1,train=[ids[i] for i in tr],test=[ids[i] for i in te]) for j,(tr,te) in enumerate(KFold(5,shuffle=True,random_state=20261015).split(ids))]
scope={};tree=ast.parse((P/'v31.py').read_text());nodes=[n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='WORDS' for t in n.targets) or isinstance(n,ast.FunctionDef) and n.name=='prompts'];exec(compile(ast.Module(body=nodes,type_ignores=[]),'prompts','exec'),scope)
s='''# Round9 — controlling amendment; supersedes conflicting DECLARED.md rules

Wording throughout: **label-free inference with label-assisted development choices**. All development numbers exploratory; patients previously informed many choices. No training, installs, downloads, external data or edits to earlier artifacts.

## Restart disclosure
The superseded first attempt produced KMEANS_CHECK.json, partial T1 predictions and timing numbers before this amendment arrived. Verified process77594 was terminated and its absence checked. The old files are preserved, not scored. No StageB was run and no Round9 labels were opened. Both stages restart from scratch in amended/. Neither incomplete predictions nor old computed checks are inputs to this attempt. Existing verified earlier-round frozen features remain valid inputs. New source stage_a_amended.py and v31_amended.py are fixed before execution.

## Ensemble, arms and settings
Reuse existing Round8 CT M1/P1/P2/P3 templates, clarified by user; CT is included in the four-normalized-text-vector ensemble. Exact all-sequence strings are in original DECLARED.md and repeated here. Same15words, no additions. V3.1-base and V3.1-shift generated at all9 cells: scales{0.5,1,2} x thresholds{0.4,0.5,0.6}, CT224/448,T1/T2 at448. StageA generates and seals ALL9 settings for BOTH arms before any mask access. Shift uses identical scale and threshold to the base setting it is compared with; no separate shift selection. Report shift at default and final frozen settings. CT224 is a transfer diagnostic with the setting chosen at448, NEVER a separately selected setting.

## Objective and nested CV
Five patient-level folds per modality, shuffle seed20261015, numeric sortedIDs, sklearn KFold. Membership below. Native-resolution perpatient POOLED IoU: average patients, then average exactly liver/rightkidney/leftkidney/spleen for MRI; liver onlyCT. One setting per sequence. Each outerfold chooses among9base448 settings using only the other4folds(16patients). Equalfold/equalpatient objectives agree because folds are same size. No learned model is fit, hence inner selection is a validation of fixed candidates on these training folds. Outer test patients excluded from selection. Final all20 setting chosen by same objective. Exact objective ties: closest to(x1,.5) in Manhattan grid steps, then higher scale, then higher threshold. No additional tuning.

## Gate controlling final freeze
For BOTH outer-selected tuned and untuned(x1,.5) use same5outerfolds; eachpatient has one out-of-fold prediction. Compute patient objective differences(tuned-default) in IoU points; pairedpatient bootstrap99%percentileCI,10000resamples,seed20261015. Adopt all20selected setting ONLY IF gain>=2.0points AND lowerCI>0 AND fewerthan3of5fold-selected settings differ from the final all20setting. User clarified this last reference is the final all20setting, not the modal fold setting. Otherwise freeze default. Report all20selection, eachfoldchoice, numberdiffering, gate and frozenchoice. No perorgan setting. Report OOF tuned, OOF default, in-sample selected and frozen results, clearly separate from the external unbiased estimate not yet available.

## Comparisons
Report every9gridcell in-sample for botharms; label grid9,no multiplicity correction. Report verifiedRound8V3-base/V3-shift(noensemble), V3.1-basedefault, V3.1-basetuned(all20selection), V3.1-basefrozen, V3.1-shiftdefault and frozen. Pairedpatient99%CIs(10000,seed20261015) of these V3.1 rows minus V3-base perorgan/sequence; CT224uses448chosen setting. MRI4organs, CTliver. Nativeprimary,224scoringsecondary, pooled andmean-slice; sampleSDddof1. PriorRound8scores notopened inStageA: only verified predictions for later comparison.

## Stage boundary and diagnostics
PartE onlyafterseal: kidney-pixel winningprompt confusion and fixedthreecentralslices for T1patients15,20,21,36,38,39. Nothing fromE maychange pipeline, prompts, freeze rule orparameters. Recordlabelreads and patients. Round8orchestrator deviation remains disclosed as inDECLARED.md(first75lineslabelmetadata beforeseal,no raw masks/nochangedparameters). Round9processguard rejects labelpaths and no scoring beforeseal.

## External preparation only
Neveredit audit/round8/external_eval.py. Create audit/round9/external_eval_v31.py. Base448ensemble plus gate-selected frozen persequence settings. Dryrunonly,labelsdisabled,noexternaldata. DICOM-only input, orientation conversion, cohort, licence, slice policy and minimum sample size remain **UNVERIFIED**, as do external performance and end-to-end external execution.
'''
for seq,fs in folds.items():
 s+=f'\n## {seq} fold membership\n'
 for f in fs:s+=f"\n- Fold {f['fold']}: outer test {','.join(f['test'])}; inner selection {','.join(f['train'])}.\n"
for seq in ['CT','T1DUAL','T2SPIR']:
 for v in ['base','P1','P2','P3']:s+=f'\n## {seq}/{v} verbatim\n\n'+'\n'.join('- '+p for p in scope['prompts'](seq,v))+'\n'
with (P/'DECLARED_AMENDMENT.md').open('x') as f:f.write(s)
with (P/'AMENDED_FOLDS.json').open('x') as f:json.dump(folds,f,indent=2)
with (P/'AMENDMENT_MANIFEST.json').open('x') as f:json.dump(dict(timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),declaration_sha256=sha(P/'DECLARED.md'),amendment_sha256=sha(P/'DECLARED_AMENDMENT.md'),folds_sha256=sha(P/'AMENDED_FOLDS.json'),first_attempt='superseded; numbers existed; bothstages restart; noStageB orlabelreads'),f,indent=2)
print('AMENDED',sha(P/'DECLARED_AMENDMENT.md'))
