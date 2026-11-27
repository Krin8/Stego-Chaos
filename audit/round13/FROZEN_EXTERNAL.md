# Round 13 frozen external contract

Status: preparation only; external, single run is the eventual evaluation status, NOT a completed run. Label-free inference with label-assisted development choices. No training. All CHAOS patients informed earlier development.

## Fixed arms
CT at input448: A1 P-B12, all20 CHAOS K8 teacher/naming/prototype fit following Round12 prototype fold procedure, generalized to all20, seed0, D2 teacher threshold0.30, prototype readout threshold0.20. A2 V3.2 ensemble V12 dense base scale1/threshold0.40. A3 ensemble V12 half-patch shift scale1/threshold0.40. A4 B12 all20 CHAOS K8+N3 F1 threshold0.30. A5 ensemble V12 shift scale1/threshold0.30 (development cross-validated calibration check). No external fitting/naming/prototype/temperature adaptation. All20 A1 assets must be constructed/verified and hashed on CHAOS before external execution; naming abstention yields empty predictions, never a label fallback.
MRI: B1 ensemble V12 base, T1 in-phase scale0.5/threshold0.30, T2 fat-suppressed scale0.5/threshold0.40. B2 ensemble V12 shift at the same settings. B3 ensemble V12 base default scale1/threshold0.50. No selection between arms. Liver, right kidney, left kidney, spleen reported separately; CT liver only.
The exact frozen extraction, prompts, preprocessing and F1 steps are copied below from FROZEN_V32.md. Round13 arm definitions above supersede its historical export/selection wording. No prompt/window/crop/normalization/F1 change; threshold differences are only those explicitly listed. Native-resolution external scoring. No STEGO or EAGLE trained head.

## Adapter contract, inherited Round11
DICOM CT: slope/intercept applied once to stored values to obtain HU. NIfTI: affine RAS to LPS, coded affine in mm, reject conflicting qform/sform, shear or nonfinite geometry; storage slope/intercept applied once, resulting CT values must be HU. Canonical frame has image-left=patient-right and anterior at top. Nearest signed permutation/flips with all axes within2.5 degrees of cardinal axes; no oblique resampling. Preserve inverse native voxel geometry. Sort DICOM by physical position, not filename. CT512 native frame restriction remains; other geometry blocks readiness rather than changing preprocessing. MRI route from documented sequence only, unknown rejected, T1 out-phase excluded. No route by appearance. MRI stored-signal compatibility must be verified from documentation.

## Evaluation contract
Primary: every axial slice of every locked included volume. Secondary: first-to-last target-organ-bearing z slice, with zero margin (0mm), chosen from labels in Stage B only; disclose label-defined range and report separately. Organ-specific secondary range; MRI four-organ secondary summary also reports the union range for consistent denominators. No-organ volume has no secondary range (NA); remains in primary.
Patient-pooled TP/FP/FN, IoU=TP/(TP+FP+FN), Dice=2TP/(2TP+FP+FN). Fully absent annotated organ + empty prediction scores1; absent annotated organ + any prediction scores0. Missing/unannotated organs are NA, not background. Report absent cases separately and empty-GT slice counts, slices with false positives, total and mean false-positive pixels. Mean, sample SD(ddof1), min,max over patients. MRI four-organ mean averages exactly four organs within patient then patients, requiring complete annotation. No CT/MRI or T1/T2 pooling. Bootstrap patient vectors jointly,95% percentile CI,10000 resamples,seed20261104. Paired mean CIs: A1-A5,A2-A5,B1-B3. No pass/fail thresholds; no multiplicity correction. Report every arm unconditionally including abstentions.

## Execution separation
Readiness is not authorization for evaluation. Stage A image-only predictions for every arm must be hashed/sealed before Stage B label access. This round permits no external label contents, label hashes, or scores. No parameter changes from external statistics, appearance or results. Preserve failed artifacts and document bugs; any method change requires approval. Ask user before the external run.

## Verbatim development freeze (historical context preserved)

# FROZEN V3.2 — base448

**Label-free inference with label-assisted development choices.** These development patients were used repeatedly. All reported development estimates are exploratory. No external evaluation has been run. No gradient training, no STEGO head, no KMeans or cluster naming is used by this dense-map candidate.

Only the base448 mode is the exported pipeline. Shift is evaluated as a diagnostic at default and frozen settings; it is not selected as the exported pipeline. One setting per sequence, shared by its organs.

## Round 12 frozen settings

| Sequence | Scale multiplier | Threshold |
|---|---:|---:|
| CT | 1 | 0.4 |
| T1DUAL | 0.5 | 0.3 |
| T2SPIR | 0.5 | 0.4 |

Base448 only. All 20 patients informed development. See ROUND12.md and cv_results.json for the amended adoption test and paired intervals.

## Preprocessing and geometry

- **CT:** native 512 × 512 images. Convert DICOM pixels with rescale slope/intercept to HU; clip to [-150, 250] and linearly scale to [0, 1]. Development PNG derivatives are decoded as uint16 / 65535. The CT body mask uses threshold 0.05, its largest 8-connected component and hole filling. Crop a square around it with a 5% margin on each side; pad outside the image with zeros.
- **T1 in-phase:** original body mask: Otsu (256 bins), opening with disk radius 3, largest component, hole filling. Clip intensities to the body's per-slice 1st–99.9th percentiles and scale to [0, 1]. Retain the original square body crop with a 5% margin.
- **T2-SPIR:** repaired body mask: threshold at one quarter of Otsu, padded closing with disk radius 5, largest component, hole filling. Use its per-slice 1st–99.9th percentiles for normalization. Resize the **full native frame**, because the earlier crop excluded anatomy. The body mask also supplies the kidney-side bounding box.
- Handle constant or empty-body slices explicitly: zero image and empty predictions, with flags. Exclude T1 out-phase.
- Replicate grayscale to three channels, resize to 448 with bilinear antialiasing, then normalize exactly once with mean [0.48145466, 0.4578275, 0.40821073] and standard deviation [0.26862954, 0.26130258, 0.27577711].
- Retain CHAOS native orientation; image-left is assumed patient-right under the verified development geometry. External orientation conversion remains **UNVERIFIED**.

## Frozen V12 extraction and text ensemble

Use BiomedCLIP ViT-B/16 in evaluation mode, with gradients disabled. A 448 image produces a 28 × 28 patch grid. The exact V12 path is:

`last block input → norm1 → attention.qkv → value third → attention.proj → trunk.norm → drop CLS → L2 normalization → fp16 storage → float32 consumption → visual.head.proj (768→512, no bias) → L2 normalization`.

This value path does not perform the attention mixing or residual update of the complete final block. The pretrained visual projection normally follows pooling; applying it to individual patches is part of this exploratory dense method.

For each of the same 15 words, encode its M1, P1, P2 and P3 prompts, normalize each embedding, average the four and normalize the average. Compute patch/text cosine similarities, multiply by the model's `exp(logit_scale)` and the frozen sequence-specific multiplier, and softmax over all 15 words. Do not substitute prompts, add competitors or use organ-specific settings. The exact scale, weight digest and source digests are recorded in FROZEN_V31.json.

## F1 and kidney sides

1. Bilinearly inverse-map the organ probability to the native frame; outside the crop is zero.
2. Apply the image-guided filter, radius 8 and epsilon 0.01, with reflect borders.
3. Threshold with `>=` the frozen sequence-specific threshold.
4. Keep the largest 8-connected 2D component, fill holes and close with disk radius 3. Closing is padded by 3 pixels, then unpadded.

Liver and spleen are processed separately. The two kidneys share one probability map: assign each entire thresholded component to a side according to its centroid x relative to the body-box midpoint, keep the largest component per side, then apply hole filling and closing. Image-left is right kidney. A component spanning the midline is assigned as a whole. No forced exclusivity is imposed between organs. No three-slice median is used.

The hard diagnostic uses prompt argmax, nearest-neighbor inverse mapping and component-side assignment without the largest-component filter.

## Shift diagnostic

The shifted arm uses input offsets (0, 0), (0, 8), (8, 0), (8, 8), with reflection padding on the bottom and right. Interleave the probability maps into a 56 × 56 grid; inverse sampling uses input centers `7.5 + 8r`. It is evaluated at default and frozen base settings, with no independent selection. CT224 is a transfer diagnostic with a 14 × 14 base grid and 28 × 28 shifted grid. Only base448 is exported.

## Selection and limits

Historical Round 9 rule (superseded for setting selection by the hashed Round 12 protocol and amendment). Five patient folds use seed 20261015. Inner selection examines nine cells (scale 0.5/1/2 × threshold 0.4/0.5/0.6) on the other 16 patients, maximizing native patient-pooled IoU averaged over patients, then over exactly four MRI organs or CT liver. Ties prefer minimum Manhattan grid distance to (1, 0.5), then higher scale, then higher threshold.

Adopt tuning only if the outer-fold gain is at least 2.0 IoU points, the paired patient-bootstrap 99% CI lower bound exceeds zero (10,000 resamples, seed 20261015), and fewer than three fold settings differ from the all-20-patient choice. Otherwise freeze (1, 0.5). CT selection uses 448 only. Part E diagnostics cannot change any setting.

This is **label-free inference with label-assisted development choices**. All development estimates are exploratory; there is no multiplicity correction. Outer CV does not undo earlier use of these patients. No external data have been accessed. DICOM-only input compatibility, orientation conversion, cohort, licence, slice policy, minimum sample size, external performance and end-to-end external execution remain **UNVERIFIED**.


Machine-readable contract SHA256 `4fbf6d0dfe27c087c9d8facebbe37bf5ed4e3705493936173412f87e1f002edc`; Stage A seal `74e23378d9a2af655424907f5177526d064341289a04ad432686511518d65a43`.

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


# User-approved resumption amendment — UTC 2026-11-04T09:40:36.479690+00:00

This amendment is recorded after the metadata-only stop and before any external pixel read, header read, timing or prediction. It supersedes conflicting original stop/licence/archive-read rules only as follows. Earlier declaration identities are preserved under history_before_mri_stress_amendment/.

1. Hydrate and read only the local extracted AMOS readme.md (not a label); report per-case sequence, phase and acquisition-plane information. No other download/network/install is authorized.
2. Record verbatim licence statements from the user and local sources in LICENCE.txt. Working restriction: attribution, non-commercial, share-alike; no data or derived-mask redistribution planned. This is a conservative working assumption, not a resolved legal interpretation or independently verified paper quote.
3. Recompute metadata CSV MD5 against524fdc33d32ca06b37ae4b5ff4ddf5f4 and whole local amos22.zip MD5 against67717b2a483ac0744c89c3016b7aaef7 (DOI10.5281/zenodo.7262581). Stop on any mismatch. Whole-archive hashing is specifically authorized: archive opaque bytes include compressed label members, but no label member may be decompressed, interpreted or separately hashed. Report this exception explicitly, not as zero archive reads. Record SHA256 alongside MD5. Use local stored official metadata; no network.
4. CT proceeds under the declared public-label, fixed random sampling and runtime rules.
5. AMOS MRI is now a SEQUENCE-UNKNOWN STRESS TEST, not the primary MRI external evaluation. No sequence is inferred from appearance. Eligible cases have public training/validation label paths and header/affine axial plane under the inherited2.5-degree near-cardinal rule. Determine stored slice normal from the third native voxel axis, record full affine/axis angles, reject non-axial/unsupported geometry and list IDs/reasons. This is a header-based plane proxy, not proof of original acquisition plane if a volume was previously resampled; disclose that limitation. Do not exclude by image appearance or organ prediction. Stop if fewer than10 qualify.
For EVERY eligible MRI case run both frozen settings as separate labelled routes, no per-scan selection: T1 route with T1 template/preprocessing,scale0.5,threshold0.30; T2 route with T2 template/preprocessing,scale0.5,threshold0.40. Preserve all original MRI comparisons: B1-T1/B2-T1 at0.5/0.30 and B1-T2/B2-T2 at0.5/0.40; B3-T1/B3-T2 defaults1/0.50. B2 has shifts. Paired B1-B3 CIs per route, all cases, no choice between routes. Settings are not claimed to match acquisition sequence. True sequence-specific primary external MRI remains unavailable. Image-only montage smallest3 eligible MRI IDs; both route interpretations disclosed. No predictions on external data this readiness round.
6. Header-only census may read NIfTI fixed headers (no pixel arrays). Raw image member CRC/size verification against the validated official archive may read eligible image bytes without decoding pixels, to establish extracted identity. Do not open or decode label members, test images or unlabeled images. Reading the ZIP directory is permitted as archive metadata for this identity check; no label-payload reads except the whole opaque checksum above.
7. Frozen arms and all remaining steps/metrics unchanged. Ask before external run. Preserve the original no-label rule, with zero external label files opened/decoded; separately report opaque archive-byte access. No new selection from external information.


## Pre-inference timing-fixture correction — 2026-11-04T09:45:13.181771+00:00
The literal CT patient3 in the initial timing plan does not exist. Before any inference or timing, use the three lowest available numeric patient IDs per modality from the sealed image-only records: {"CT": ["1", "2", "5"], "T1DUAL": ["1", "2", "3"], "T2SPIR": ["1", "2", "3"]}. No pixel, prediction or label information determined this correction. Other rules unchanged.
