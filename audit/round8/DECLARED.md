# Round8 — declaration before new measurements

No training,installs,downloads,network,source edits,state-changing Git or modification of any earlier/sealed artifact. Newfiles onlyaudit/round8. CPUtorch.set_num_threads(2). Every result exploratory: all20CT and20MRI patients informed earlier choices. Scripts fixed during execution. Report allarms; no tuning/selection after scoring.

## Freeze and image-only arms
FROZEN_V3.md defines CT/T1/T2 separately and is hashed with this declaration. V3-base=M1;V3-shift=M3. MRI T1 originalcrop/T2repairedfullframe,448. Reuse verifiedRound6V12base/shift predictions; sensitivity uses verifiedRound5normalizedfp16V12features and newly encoded declared prompts. No label files/savedscores opened inStageA. Three paraphrases are three independent complete15-prompt arms (P1/P2/P3), not an ensemble. Organ-only is bare15names with the SAME15competitors. One-factor-at-a-time scale0.5,scale2,threshold0.4,threshold0.6, allrelative toV3-base; no factorial combinations. Fixed base threshold0.5/scale1. Save all15baseprobabilities for prompt-confusion diagnostics. Check exact baseprediction agreement on first/middle/last slices before reporting. Never pick a preferred sensitivity setting. Summarize range across variants, not best-variant adoption.

## CT symmetry
V3-base andV3-shift atinput224 and448 onall2341slices/20patients; native512primary,224secondary scoring. No fitting for dense methods. Comparator is unchangedRound7V12K8+N3 fitsseeds0,1,2 ontrain16, reusedcentres/naming/temperature. Extend predictions toall20; separately report train16 (fit-population evaluation) andval4 (heldoutfromclustering). Equal-patient averages;seedmean averages scores perpatient,not masks or60independentpatients. Verify472validationpredictions matchRound7 forbase/KMeans. Do not refitKMeans onall20. No labels used forCTnaming.

## Numerical experiment E
T1B12 only (the historicalR0a path, notV3V12); originalnormalization/crop,all500slices20patients/all784tokens,seed0,K8,k-means++,n_init3,max_iter100,tol1e-4,Lloyd,copy_x=True,CPU2threads. Two arms: fresh final-block output→ownfinalnorm→dropCLS→L2 savedfp32; historicalRound5fp16B12cache readfloat32. Samefit/naming/refinement implementations/settings forboth. N1 same200nearestbodypatchcrop rule and15prompts,N2sameanatomy,N3agreement. No labelsbeforeseal. Reportfeaturemax/RMS, exactfp16roundingcheck, partitionARI andmaximum-overlapagreement,thenN3nativeIoU/Dice afterseal. Cache-versusfresh may also differ in extraction numerics; ifnotexactrounding, doNOTattributeallchanges solelytostorageprecision. No additional arms.

## Scoring and failures, after shared seal
AllnewCT,MRI,numericalpredictions and allreferencedprediction/cachehashes sealedbefore anylabelread. StageBlabels forscoring/diagnostics only. MRIcodes63/126/189/252; nativeprimary,224secondary. PerpatientpoolTP/FP/FN→IoU/Dice; equalpatientmean±sampleSD(ddof1),min,max; mean-slice secondary(empty-empty=1;empty pooled denominator=0). CTlabelconversion unchangedCHAOS._load_mask.
Pairedpercentile99%CIs:10000patientresamples,seed20261014, samepatientalignment, armminusV3-base forMRIsensitivity andshift; denseCTminus eachK8seed andseedmean. CIincluding0=notdistinguishable. No multiplicitycorrection; exploratory,no externalclaim. Reportperpatientkidney/spleen, T1pairedleftminusrightIoU/Dice with99%CI. At eachtruekidneypixel, argmax among15 bilinearlyinverse-mapped baseprompt probabilities (tie lowestwordindex); outsidecrop remainsallzero, flaggedoutsideframe and includedtie-to-liver todisclose convention. Report right/left/combined counts,promptpercentages; thisrawpromptdiagnostic isnotF1confusion. T2patient15:fivecentralphysicallyorderedimages selectedbypositionbefore predictions, GT/baseF1overlay and15promptmeanprobabilities overbody and(overlabels,StageBonly) eachorgan. No newmethodarm.

## External plan
Write-only cohortagnosticplan withlicence/label/geometrychecklists; nocohortselected/downloaded/accessed. V3-base448single-runevaluatorseparatesimage-onlypredictionprocess/sealfromscoringprocess. Dryrun onlyemptyimage-manifest schema/CLI checks, opensnolabelsorimagepixels,no modelinference. Externallicence,compatibilityandperformance UNVERIFIED. No externalexecution.

## Integrity
Recordsource/weights/reusedartifacthashes,readledgers,timestamps. VerifyFROZEN/DECLAREDhashes beforeStageA. SharedSTAGE_A_SEAL beforeStageB. Ifapost-sealmethodbugisfound,preserveattemptandrerunbothstageswithdisclosure. OutputsROUND8.md,complete tables,machine-readableresults,figures,ledger,finalmanifest. CTfit andbare-name interpretations were stated before execution; theypreserveRound7fit and15competitorlist. No score-guided decisions.

## T1DUAL / base prompts verbatim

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

## T1DUAL / P1 prompts verbatim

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

## T1DUAL / P2 prompts verbatim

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

## T1DUAL / P3 prompts verbatim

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

## T1DUAL / bare prompts verbatim

- liver
- spleen
- kidney
- stomach
- pancreas
- gallbladder
- aorta
- vertebra
- muscle
- subcutaneous fat
- bowel
- lung
- heart
- rib
- air

## T2SPIR / base prompts verbatim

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

## T2SPIR / P1 prompts verbatim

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

## T2SPIR / P2 prompts verbatim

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

## T2SPIR / P3 prompts verbatim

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

## T2SPIR / bare prompts verbatim

- liver
- spleen
- kidney
- stomach
- pancreas
- gallbladder
- aorta
- vertebra
- muscle
- subcutaneous fat
- bowel
- lung
- heart
- rib
- air
