# Round9 — controlling amendment; supersedes conflicting DECLARED.md rules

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

## CT fold membership

- Fold 1: outer test 16,21,24,25; inner selection 1,2,5,6,8,10,14,18,19,22,23,26,27,28,29,30.

- Fold 2: outer test 1,22,23,26; inner selection 2,5,6,8,10,14,16,18,19,21,24,25,27,28,29,30.

- Fold 3: outer test 8,27,29,30; inner selection 1,2,5,6,10,14,16,18,19,21,22,23,24,25,26,28.

- Fold 4: outer test 10,18,19,28; inner selection 1,2,5,6,8,14,16,21,22,23,24,25,26,27,29,30.

- Fold 5: outer test 2,5,6,14; inner selection 1,8,10,16,18,19,21,22,23,24,25,26,27,28,29,30.

## T1DUAL fold membership

- Fold 1: outer test 15,21,32,33; inner selection 1,2,3,5,8,10,13,19,20,22,31,34,36,37,38,39.

- Fold 2: outer test 1,22,31,34; inner selection 2,3,5,8,10,13,15,19,20,21,32,33,36,37,38,39.

- Fold 3: outer test 8,36,38,39; inner selection 1,2,3,5,10,13,15,19,20,21,22,31,32,33,34,37.

- Fold 4: outer test 10,19,20,37; inner selection 1,2,3,5,8,13,15,21,22,31,32,33,34,36,38,39.

- Fold 5: outer test 2,3,5,13; inner selection 1,8,10,15,19,20,21,22,31,32,33,34,36,37,38,39.

## T2SPIR fold membership

- Fold 1: outer test 15,21,32,33; inner selection 1,2,3,5,8,10,13,19,20,22,31,34,36,37,38,39.

- Fold 2: outer test 1,22,31,34; inner selection 2,3,5,8,10,13,15,19,20,21,32,33,36,37,38,39.

- Fold 3: outer test 8,36,38,39; inner selection 1,2,3,5,10,13,15,19,20,21,22,31,32,33,34,37.

- Fold 4: outer test 10,19,20,37; inner selection 1,2,3,5,8,13,15,21,22,31,32,33,34,36,38,39.

- Fold 5: outer test 2,3,5,13; inner selection 1,8,10,15,19,20,21,22,31,32,33,34,36,37,38,39.

## CT/base verbatim

- an axial abdominal CT image showing the liver
- an axial abdominal CT image showing the spleen
- an axial abdominal CT image showing the kidney
- an axial abdominal CT image showing the stomach
- an axial abdominal CT image showing the pancreas
- an axial abdominal CT image showing the gallbladder
- an axial abdominal CT image showing the aorta
- an axial abdominal CT image showing the vertebra
- an axial abdominal CT image showing the muscle
- an axial abdominal CT image showing the subcutaneous fat
- an axial abdominal CT image showing the bowel
- an axial abdominal CT image showing the lung
- an axial abdominal CT image showing the heart
- an axial abdominal CT image showing the rib
- an axial abdominal CT image showing the air

## CT/P1 verbatim

- an axial abdominal CT scan depicting the liver
- an axial abdominal CT scan depicting the spleen
- an axial abdominal CT scan depicting the kidney
- an axial abdominal CT scan depicting the stomach
- an axial abdominal CT scan depicting the pancreas
- an axial abdominal CT scan depicting the gallbladder
- an axial abdominal CT scan depicting the aorta
- an axial abdominal CT scan depicting the vertebra
- an axial abdominal CT scan depicting the muscle
- an axial abdominal CT scan depicting the subcutaneous fat
- an axial abdominal CT scan depicting the bowel
- an axial abdominal CT scan depicting the lung
- an axial abdominal CT scan depicting the heart
- an axial abdominal CT scan depicting the rib
- an axial abdominal CT scan depicting the air

## CT/P2 verbatim

- a cross-sectional abdominal CT image of the liver
- a cross-sectional abdominal CT image of the spleen
- a cross-sectional abdominal CT image of the kidney
- a cross-sectional abdominal CT image of the stomach
- a cross-sectional abdominal CT image of the pancreas
- a cross-sectional abdominal CT image of the gallbladder
- a cross-sectional abdominal CT image of the aorta
- a cross-sectional abdominal CT image of the vertebra
- a cross-sectional abdominal CT image of the muscle
- a cross-sectional abdominal CT image of the subcutaneous fat
- a cross-sectional abdominal CT image of the bowel
- a cross-sectional abdominal CT image of the lung
- a cross-sectional abdominal CT image of the heart
- a cross-sectional abdominal CT image of the rib
- a cross-sectional abdominal CT image of the air

## CT/P3 verbatim

- the liver visible in an axial abdominal CT image
- the spleen visible in an axial abdominal CT image
- the kidney visible in an axial abdominal CT image
- the stomach visible in an axial abdominal CT image
- the pancreas visible in an axial abdominal CT image
- the gallbladder visible in an axial abdominal CT image
- the aorta visible in an axial abdominal CT image
- the vertebra visible in an axial abdominal CT image
- the muscle visible in an axial abdominal CT image
- the subcutaneous fat visible in an axial abdominal CT image
- the bowel visible in an axial abdominal CT image
- the lung visible in an axial abdominal CT image
- the heart visible in an axial abdominal CT image
- the rib visible in an axial abdominal CT image
- the air visible in an axial abdominal CT image

## T1DUAL/base verbatim

- an axial T1-weighted in-phase MRI image of the abdomen showing the liver
- an axial T1-weighted in-phase MRI image of the abdomen showing the spleen
- an axial T1-weighted in-phase MRI image of the abdomen showing the kidney
- an axial T1-weighted in-phase MRI image of the abdomen showing the stomach
- an axial T1-weighted in-phase MRI image of the abdomen showing the pancreas
- an axial T1-weighted in-phase MRI image of the abdomen showing the gallbladder
- an axial T1-weighted in-phase MRI image of the abdomen showing the aorta
- an axial T1-weighted in-phase MRI image of the abdomen showing the vertebra
- an axial T1-weighted in-phase MRI image of the abdomen showing the muscle
- an axial T1-weighted in-phase MRI image of the abdomen showing the subcutaneous fat
- an axial T1-weighted in-phase MRI image of the abdomen showing the bowel
- an axial T1-weighted in-phase MRI image of the abdomen showing the lung
- an axial T1-weighted in-phase MRI image of the abdomen showing the heart
- an axial T1-weighted in-phase MRI image of the abdomen showing the rib
- an axial T1-weighted in-phase MRI image of the abdomen showing the air

## T1DUAL/P1 verbatim

- an axial T1-weighted in-phase MRI scan depicting the liver
- an axial T1-weighted in-phase MRI scan depicting the spleen
- an axial T1-weighted in-phase MRI scan depicting the kidney
- an axial T1-weighted in-phase MRI scan depicting the stomach
- an axial T1-weighted in-phase MRI scan depicting the pancreas
- an axial T1-weighted in-phase MRI scan depicting the gallbladder
- an axial T1-weighted in-phase MRI scan depicting the aorta
- an axial T1-weighted in-phase MRI scan depicting the vertebra
- an axial T1-weighted in-phase MRI scan depicting the muscle
- an axial T1-weighted in-phase MRI scan depicting the subcutaneous fat
- an axial T1-weighted in-phase MRI scan depicting the bowel
- an axial T1-weighted in-phase MRI scan depicting the lung
- an axial T1-weighted in-phase MRI scan depicting the heart
- an axial T1-weighted in-phase MRI scan depicting the rib
- an axial T1-weighted in-phase MRI scan depicting the air

## T1DUAL/P2 verbatim

- a cross-sectional T1-weighted in-phase MRI image of the liver
- a cross-sectional T1-weighted in-phase MRI image of the spleen
- a cross-sectional T1-weighted in-phase MRI image of the kidney
- a cross-sectional T1-weighted in-phase MRI image of the stomach
- a cross-sectional T1-weighted in-phase MRI image of the pancreas
- a cross-sectional T1-weighted in-phase MRI image of the gallbladder
- a cross-sectional T1-weighted in-phase MRI image of the aorta
- a cross-sectional T1-weighted in-phase MRI image of the vertebra
- a cross-sectional T1-weighted in-phase MRI image of the muscle
- a cross-sectional T1-weighted in-phase MRI image of the subcutaneous fat
- a cross-sectional T1-weighted in-phase MRI image of the bowel
- a cross-sectional T1-weighted in-phase MRI image of the lung
- a cross-sectional T1-weighted in-phase MRI image of the heart
- a cross-sectional T1-weighted in-phase MRI image of the rib
- a cross-sectional T1-weighted in-phase MRI image of the air

## T1DUAL/P3 verbatim

- the liver visible in an axial T1-weighted in-phase MRI image
- the spleen visible in an axial T1-weighted in-phase MRI image
- the kidney visible in an axial T1-weighted in-phase MRI image
- the stomach visible in an axial T1-weighted in-phase MRI image
- the pancreas visible in an axial T1-weighted in-phase MRI image
- the gallbladder visible in an axial T1-weighted in-phase MRI image
- the aorta visible in an axial T1-weighted in-phase MRI image
- the vertebra visible in an axial T1-weighted in-phase MRI image
- the muscle visible in an axial T1-weighted in-phase MRI image
- the subcutaneous fat visible in an axial T1-weighted in-phase MRI image
- the bowel visible in an axial T1-weighted in-phase MRI image
- the lung visible in an axial T1-weighted in-phase MRI image
- the heart visible in an axial T1-weighted in-phase MRI image
- the rib visible in an axial T1-weighted in-phase MRI image
- the air visible in an axial T1-weighted in-phase MRI image

## T2SPIR/base verbatim

- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the liver
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the spleen
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the kidney
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the stomach
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the pancreas
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the gallbladder
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the aorta
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the vertebra
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the muscle
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the subcutaneous fat
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the bowel
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the lung
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the heart
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the rib
- an axial T2-weighted fat-suppressed MRI image of the abdomen showing the air

## T2SPIR/P1 verbatim

- an axial T2-weighted fat-suppressed MRI scan depicting the liver
- an axial T2-weighted fat-suppressed MRI scan depicting the spleen
- an axial T2-weighted fat-suppressed MRI scan depicting the kidney
- an axial T2-weighted fat-suppressed MRI scan depicting the stomach
- an axial T2-weighted fat-suppressed MRI scan depicting the pancreas
- an axial T2-weighted fat-suppressed MRI scan depicting the gallbladder
- an axial T2-weighted fat-suppressed MRI scan depicting the aorta
- an axial T2-weighted fat-suppressed MRI scan depicting the vertebra
- an axial T2-weighted fat-suppressed MRI scan depicting the muscle
- an axial T2-weighted fat-suppressed MRI scan depicting the subcutaneous fat
- an axial T2-weighted fat-suppressed MRI scan depicting the bowel
- an axial T2-weighted fat-suppressed MRI scan depicting the lung
- an axial T2-weighted fat-suppressed MRI scan depicting the heart
- an axial T2-weighted fat-suppressed MRI scan depicting the rib
- an axial T2-weighted fat-suppressed MRI scan depicting the air

## T2SPIR/P2 verbatim

- a cross-sectional T2-weighted fat-suppressed MRI image of the liver
- a cross-sectional T2-weighted fat-suppressed MRI image of the spleen
- a cross-sectional T2-weighted fat-suppressed MRI image of the kidney
- a cross-sectional T2-weighted fat-suppressed MRI image of the stomach
- a cross-sectional T2-weighted fat-suppressed MRI image of the pancreas
- a cross-sectional T2-weighted fat-suppressed MRI image of the gallbladder
- a cross-sectional T2-weighted fat-suppressed MRI image of the aorta
- a cross-sectional T2-weighted fat-suppressed MRI image of the vertebra
- a cross-sectional T2-weighted fat-suppressed MRI image of the muscle
- a cross-sectional T2-weighted fat-suppressed MRI image of the subcutaneous fat
- a cross-sectional T2-weighted fat-suppressed MRI image of the bowel
- a cross-sectional T2-weighted fat-suppressed MRI image of the lung
- a cross-sectional T2-weighted fat-suppressed MRI image of the heart
- a cross-sectional T2-weighted fat-suppressed MRI image of the rib
- a cross-sectional T2-weighted fat-suppressed MRI image of the air

## T2SPIR/P3 verbatim

- the liver visible in an axial T2-weighted fat-suppressed MRI image
- the spleen visible in an axial T2-weighted fat-suppressed MRI image
- the kidney visible in an axial T2-weighted fat-suppressed MRI image
- the stomach visible in an axial T2-weighted fat-suppressed MRI image
- the pancreas visible in an axial T2-weighted fat-suppressed MRI image
- the gallbladder visible in an axial T2-weighted fat-suppressed MRI image
- the aorta visible in an axial T2-weighted fat-suppressed MRI image
- the vertebra visible in an axial T2-weighted fat-suppressed MRI image
- the muscle visible in an axial T2-weighted fat-suppressed MRI image
- the subcutaneous fat visible in an axial T2-weighted fat-suppressed MRI image
- the bowel visible in an axial T2-weighted fat-suppressed MRI image
- the lung visible in an axial T2-weighted fat-suppressed MRI image
- the heart visible in an axial T2-weighted fat-suppressed MRI image
- the rib visible in an axial T2-weighted fat-suppressed MRI image
- the air visible in an axial T2-weighted fat-suppressed MRI image
