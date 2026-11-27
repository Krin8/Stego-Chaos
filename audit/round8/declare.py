from pathlib import Path
import json,hashlib,datetime
P=Path(__file__).resolve().parent
words=['liver','spleen','kidney','stomach','pancreas','gallbladder','aorta','vertebra','muscle','subcutaneous fat','bowel','lung','heart','rib','air']
prompts={}
for seq,phrase in [('CT','abdominal CT'),('T1DUAL','T1-weighted in-phase MRI'),('T2SPIR','T2-weighted fat-suppressed MRI')]:
 base='an axial abdominal CT image showing the {w}' if seq=='CT' else f'an axial {phrase} image of the abdomen showing the '+'{w}'
 templates={'base':base,'P1':f'an axial {phrase} scan depicting the '+'{w}','P2':f'a cross-sectional {phrase} image of the '+'{w}','P3':'the {w}'+f' visible in an axial {phrase} image'}
 prompts[seq]={k:[s.format(w=w) for w in words] for k,s in templates.items()};prompts[seq]['bare']=words
params=dict(organ_only='bare15',CT_fit='train16',bootstrap_seed=20261014,bootstrap_resamples=10000,prompts=prompts)
fixed='''# FROZEN V3 — exploratory development candidate

V3-base = M1-V12,15 competing prompts,no shifts. V3-shift = M3-V12, identical except four half-patch offsets. Neither is selected by Round8 scores. Default external candidate is V3-base. All patients have informed earlier choices; not an untouched evaluation.

## CT
Native512×512, no flip/transpose or spacing resampling. HU via DICOM slope/intercept; window[-150,250],linear[0,1],round to uint16/65535 to reproduce derivatives. Body mask threshold>0.05 on windowed image,8-connected largest component,hole fill; square body box with5% margin per side,zero outside. Use original saved boxes for development. The raw-HU>-500 body used for N2 is separate from this image crop. CT dense maps have no N2 or fit.

## T1 in-phase
Exclude out-phase. Original body rule:256-bin Otsu,opening disk3,largest8-connected component,hole fill. Per-slice body1st–99.9th percentile clip and[0,1]scale. Original square body crop with5%margin per side,zero padding. Constant/empty-body slices predict empty and are flagged. No intensity parameter adjustment.

## T2-SPIR
Repaired mask: threshold at0.25×Otsu,closing disk5 withzero padding,largest8-connected component,hole fill. Use mask only for per-slice body1–99.9 percentile normalization/body-box kidney split. FULL FRAME (square zero padding if rectangular), not body crop. Reason: original T2 body/crop could omit anatomy; the repaired-mask/full-frame choice was informed by prior scored development rounds and is not label-independent model selection. Constant/empty-body handling asT1.

## Shared extractor and logits
Replicate grayscale3; resize448 bilinear antialias=True; normalize once with mean[0.48145466,0.4578275,0.40821073],std[0.26862954,0.26130258,0.27577711]. Frozen local BiomedCLIP ViT-B/16,eval,inference_mode,CPU2threads.448→28×28; CT224 diagnostic→14×14.
V12 exact path: final block input→blocks[11].norm1→attn.qkv→value third→attn.proj→trunk.norm→dropCLS→L2. No last-block attention mixing,residual or MLP. Baseline token storage fp16, readfloat32→visual.head.proj(768→512,bias-free)→L2. Normal tower projects pooledCLS; projecting individual patches is our experimental adaptation. Text tower embeddings L2. Logits=exp(model.logit_scale)×cosine; softmax across15prompts. Saved modelscale85.2322769165039 (verified against model at runtime); temperature reciprocal. No learned head,clustering,naming or abstention in V3.
V3-shift: reflect-pad bottom/right8 inputpixels; windows(0,0),(0,8),(8,0),(8,8). Normalized tokens fp16 before projection for every offset. Interleave probabilities at centers7.5+8*r/c→56×56 at448 (28×28 at224). Inverse map uses actual centers,border replication inside crop,zero outside. No averaging logits,no prompt changes.

## F1 and kidney side
Organsoftmax→bilinear inverse crop(fullframe forT2)→guided filter radius8,epsilon0.01,reflect→threshold>=0.5→largest8-connected component→hole fill(default4-connected background)→binary closing disk3,zero-pad3 then crop. No F2. Hard argmax reported separately.
One kidney prompt. Assign each entire8-connected component by mean column relative to body-box midpoint: image-left=patient-right. Hard retains components eachside;F1 largest component perside then morphology. A midline-crossing component is not split. Independent organ masks may overlap. Dense methods do not abstain; empty threshold masks are empty predictions.
'''
for seq in prompts:
 fixed+='\n## '+seq+' M1 prompts, verbatim\n\n'+'\n'.join('- '+p for p in prompts[seq]['base'])+'\n'
declared='''# Round8 — declaration before new measurements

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
Write-only cohortagnosticplan withlicence/label/geometrychecklists; nocoho rtselected/downloaded/accessed. V3-base448single-runevaluatorseparatesimage-onlypredictionprocess/sealfromscoringprocess. Dryrun onlyemptyimage-manifest schema/CLI checks, opensnolabelsorimagepixels,no modelinference. Externallicence,compatibilityandperformance UNVERIFIED. No externalexecution.

## Integrity
Recordsource/weights/reusedartifacthashes,readledgers,timestamps. VerifyFROZEN/DECLAREDhashes beforeStageA. SharedSTAGE_A_SEAL beforeStageB. Ifapost-sealmethodbugisfound,preserveattemptandrerunbothstageswithdisclosure. OutputsROUND8.md,complete tables,machine-readableresults,figures,ledger,finalmanifest. CTfit andbare-name interpretations were stated before execution; theypreserveRound7fit and15competitorlist. No score-guided decisions.
'''.replace('nocoho rt','nocohort')
for seq in ['T1DUAL','T2SPIR']:
 for variant in ['base','P1','P2','P3','bare']:
  declared+='\n## '+seq+' / '+variant+' prompts verbatim\n\n'+'\n'.join('- '+p for p in prompts[seq][variant])+'\n'
for n,s in [('FROZEN_V3.md',fixed),('DECLARED.md',declared)]:
 with (P/n).open('x') as f:f.write(s)
with (P/'PARAMETERS.json').open('x') as f:json.dump(params,f,indent=2)
m={'timestamp':datetime.datetime.now(datetime.timezone.utc).isoformat(),'declaration_sha256':hashlib.sha256((P/'DECLARED.md').read_bytes()).hexdigest(),'frozen_v3_sha256':hashlib.sha256((P/'FROZEN_V3.md').read_bytes()).hexdigest(),'parameters_sha256':hashlib.sha256((P/'PARAMETERS.json').read_bytes()).hexdigest(),'status':'declared before new measurements'}
with (P/'MANIFEST.json').open('x') as f:json.dump(m,f,indent=2)
print(json.dumps(m,indent=2))
