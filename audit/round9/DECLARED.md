# Round 9: predeclared V3.1 development experiment

All patients informed earlier choices. All development estimates, including nested CV, are exploratory; only a later untouched external run can give an unbiased external estimate. No training, downloads, installs, external data, state-changing Git or earlier-artifact changes. New files only audit/round9. CPU, two Torch threads. No script changes during a run.

## Label-use boundary and history
Stage A opens image-only records, images, weights, frozen feature caches and image-only fit metadata; never masks, label metadata, saved scoring tables or label-derived summaries. It generates EVERY candidate prediction, records read accesses and seals them with SHA256 and UTC timestamps before Stage B. Stage B may open masks for the declared parameter selection, scoring and failure analysis only. All settings and tie rules below are fixed now. If a post-seal bug changes predictions, preserve that attempt and rerun both stages with disclosure.
Round 8 deviation: its orchestrator opened the first 75 lines of audit/mri/phase0_label_records.json before the shared seal (mask paths and organ pixel counts, no raw masks); no parameters were changed. Its Stage A inference subprocesses were label-blind, but the overall preparation was not. Round 9 does not inherit a claim of untouched validation.

## Fixed methods
Reuse Round 8 V12 and F1 functions, with the ONLY text change an equal-weight ensemble: for EACH of the same 15 words, L2-normalize each M1/P1/P2/P3 text embedding, average the four vectors, L2-normalize the average. No additional prompt or word. Complete strings follow. Frozen BiomedCLIP, model logit scale exp(logit_scale), no head, no fitting.
V12: last transformer block input -> norm1 -> qkv value third -> attention output projection -> model final norm -> drop CLS -> L2 normalize -> fp16 cache -> float32 -> visual head projection 768 to512 -> L2 -> text cosine. Applying the visual projection separately to patches is exploratory; the pretrained tower normally pools before its joint-space projection.
CT: HU[-150,250] mapped0..1 (existing uint16 derivatives decoded /65535); label-free body crop with5% margin. T1: original Otsu/opening3/largest/hole-filled body mask, within-body1..99.9 percentiles, original square crop5%margin. T2: repaired quarter-Otsu/closing5/largest/hole-filled mask for intensity and side geometry; FULL FRAME, to avoid historical crop loss. MRI constant/empty slices return empty predictions. Grayscale replicated3; BiomedCLIP mean[.48145466,.4578275,.40821073],std[.26862954,.26130258,.27577711] applied once; bilinear antialiased input resize.
448input28x28; CT224input14x14. Base probabilities bilinearly inverse-cropped to native frame. F1: image-guided filter radius8 epsilon.01 -> threshold -> largest8-connected component -> per-slice hole fill -> closing disk3, padded3 then unpad. Kidney: split WHOLE components by centroid x relative to body-box midpoint (image-left=patient-right), largest per side, morphology separately. Organs may overlap. No N1/N2/N3 cluster naming in dense V3.1.
Shift: four copies(0,0),(0,8),(8,0),(8,8) in INPUT pixels; reflect pad bottom/right; interleave probabilities on56x56(448) or28x28(224); inverse sampling centers7.5+8r. No tunable shift. Base and shift at default scale1 threshold.5 on all20CT at224/448 and all20T1/T2 at448. Shift remains a fixed diagnostic; only BASE is tuned/frozen.

## Nested CV and final freeze
Base grid9: scale multipliers[.5,1,2] x thresholds[.4,.5,.6], all generated and sealed first. Native-resolution patient-pooled IoU is the selection objective: equal mean of4organs on MRI, liver onCT. No Dice, mean-slice score or organ-specific setting used for selection. Five patient folds: sort numeric patient IDs, sklearn KFold(n_splits=5,shuffle=True,random_state=20261015). No slices cross folds. For each outer fold, select on the OTHER four folds by the equal mean of their per-patient objective values; this is the inner selection. No model fitting is involved, so an additional inner fitted-model loop is unnecessary. Outer test labels are never used to select that fold's setting. Report outer held-out20patient scores, each fold choice, mean objective and variation of settings. Final setting = same objective on all20patients. Exact ties broken by preference[(1,.5),(.5,.5),(2,.5),(1,.4),(1,.6),(.5,.4),(.5,.6),(2,.4),(2,.6)]; no post-result tuning.
CT final setting selected at448 ONLY;224 grid is diagnostic with its own nested estimate, does not determine external frozen settings. FROZEN_V31.md/.json written after selection, records final settings per sequence, prompts and full fixed recipe. Only base448 exported as V3.1; no score-based choice between base/shift.

## Scoring/reporting
Native primary,224 scoring secondary. Per-patient pooled TP/FP/FN ->IoU/Dice; equalpatient mean+-sampleSD(ddof1),min,max. Mean-slice secondary; empty-empty slice=1; empty pooled denominator=0. CT actual project CHAOS._load_mask; MRI63liver126RK189LK252spleen. Report all9base settings, fixed shift, perpatient values. Outer CV versus resubstitution(final setting on same20). Bootstrap descriptive99%CI of patient objective mean,10000resamples,seed20261015; not corrected for earlier development. Fold setting variation explicitly instability.
Kidney prompt confusion: inverse-bilinear ensemble base15 probabilities, argmax word (ties earliest), at trueRK/LK pixels. Outsidecrop allzero flagged, ties go liver. Does not alter F1. T1patients15,20,21,36,38,39: three physically central slices perpatient, chosen without labels, overlays input/GT/winning prompts/final-selectedF1; all after seal. Report all prompt counts.
CT KMeans audit only: SHA256 centers.npy for seeds0,1,2 at224and448 fromRound7; exact-array and optimal centroid-permutation distance checks; no new KMeans fits.

## External preparation
Copy external_eval.py into this directory for frozen base448 ensemble and final per-sequence scale/threshold. Predict phase receives no label argument, seals predictions before separate scoring. Dryrun uses local image-only metadata (firstCT,T1,T2record), validates schema/frozen contract, reads NO image pixels or labels and performs NO inference. No external images opened. Licence/orientation/cohort compatibility and external performance remain UNVERIFIED. Record dryrun's limited scope.

## CT / base verbatim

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

## CT / P1 verbatim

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

## CT / P2 verbatim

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

## CT / P3 verbatim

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

## T1DUAL / base verbatim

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

## T1DUAL / P1 verbatim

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

## T1DUAL / P2 verbatim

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

## T1DUAL / P3 verbatim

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

## T2SPIR / base verbatim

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

## T2SPIR / P1 verbatim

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

## T2SPIR / P2 verbatim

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

## T2SPIR / P3 verbatim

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
