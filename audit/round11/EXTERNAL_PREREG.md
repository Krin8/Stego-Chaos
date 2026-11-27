# External evaluation pre-registration — frozen V3.1

Status: HASHED TEMPLATE; NOT CLEARED FOR EXTERNAL EXECUTION. Fill every USER field, review and hash the completed version before prediction. No external cohort has been accessed. This is **label-free inference with label-assisted development choices**. The CHAOS development patients informed prior choices; this future evaluation is intended to be independent. No prospective transfer claim is made here.

## 1. Cohort, eligibility and case lock

- Cohort name: **USER**. Version/release and accession: **USER**.
- Official source/documentation: **USER**. Licence identifier/version, local permission record and permitted use/publication: **USER**. No licence assertions have been inferred.
- Archive/checksum and root: **USER**. Existing local availability: **USER**. Do not download without separate authorization.
- Inclusion criteria: **USER** (target acquisition types, contrast phases, anatomical coverage, age/population and annotation completeness). Exclusions: **USER** (document objective image/metadata eligibility reasons). No inclusion or exclusion by prediction quality or measured performance.
- Freeze case list (patient pseudonym, sequence/series UID, image hashes, physical slice order, acquisition metadata, annotation completeness) and its SHA256 **USER** before any prediction. Patient independence and no CHAOS duplicate cases: **USER**.
- One eligible series per patient/sequence unless a metadata-only tie rule is frozen here: **USER**. Never choose the best-looking prediction.
- Minimum evaluable independent patients per sequence: **USER**. Planned n and precision target: **USER**, informed by SAMPLE_SIZE.md. Any shortfall is reported; no data-dependent expansion.

## 2. Organ IDs and geometry

Canonical output order: liver, right kidney, left kidney, spleen; separate binary masks can overlap. Kidney names refer to the patient's own right/left, not viewer coordinates. CT primary endpoint is liver only; MRI is exactly these four organs.

External annotation mapping (explicit ID lists; do not assume CHAOS codes): liver **USER**; right kidney **USER**; left kidney **USER**; spleen **USER**; background **USER**; ignore/unannotated **USER**. Mapping provenance/manual and missing-organ policy: **USER**. Unknown IDs and overlaps between ID lists are hard errors. An unannotated organ is missing, not negative. Ground-truth laterality must be confirmed from documentation before scoring; do not infer it from model scores.

For every DICOM slice normalize increasing-column and increasing-row direction vectors; normal = normalized cross product. Angle = acos(max absolute Cartesian component). Require distinct nearest axes, normal nearest superior/inferior, unit vectors within 0.001 and dot product <=0.001 in magnitude. All three angles must be <=2.5 degrees. No interpolation or resampling: transpose/flip into nearest +L columns/+P rows. These are dominant directions; residual obliquity remains. Keep IOP, IPP, spacing, native shape and exact inverse. Sort by IPP projected onto the series normal, not filename, InstanceNumber or z alone. Reject duplicates, inconsistent orientations and nonuniform positions for a single-affine NIfTI conversion (a DICOM slice list may preserve irregular spacing).

For NIfTI, convert affine world RAS to LPS by diag(-1,-1,1,1). Require a coded affine, mm units, nonsingular finite 3D geometry, no significant shear (normalized axis Gram matrix within 0.001 of identity); conflicting coded qform/sform (>0.0001 mm absolute coefficient tolerance) is rejected. Apply nearest signed 3D axis permutation to (superior slice, posterior row, left column). Store the original affine and voxel-index transform; inverse-permute predictions to original voxel indexing before scoring. No angle-correction resampling. All 48 stored-axis order/sign combinations are supported; actual substantially oblique anatomical planes are not. No coordinates are inferred from pixel/label appearance.

## 3. Slice policy — applied after prediction

Stage A predicts every acquired slice of the locked eligible series without reading annotations. Stage B primary range is first to last slice with ANY included labeled organ, plus **M=0 mm** on either side measured along the physical slice normal (unchanged from the previous zero-slice margin; do not round by slice count) (clamped to series bounds). This is a **label-defined evaluation range**, not label-free case selection. Compute it only after all predictions for all declared arms have been sealed. For CT the included set is liver; for MRI it is the union of all four organs, shared by every arm. If none is labeled present in an otherwise completely annotated case, score the whole acquired series, report separately and include as declared. Missing annotation coverage is not treated as absence.

Secondary range: all slices with nonempty image-only body mask, recorded in Stage A. Report slice counts and exclusions for both policies and every patient. The label-defined range can omit distant false positives, so both policies must be shown. Full-series images and completeness information are **USER** prerequisites.

## 4. Fixed candidate and sequence routing

Primary: V3.1-base, 448 input, V12, 15-word normalized M1/P1/P2/P3 text ensemble, no head, no k-means. Secondary: V3.1-shift with four offsets (0,0),(0,8),(8,0),(8,8), same frozen sequence settings; no arm selection.

CT: scale 1, threshold 0.4. T1 in-phase: scale 1, threshold 0.5. T2 fat-suppressed: scale 0.5, threshold 0.4. T1 out-phase is excluded. External cohort exact SeriesDescription/ProtocolName/SequenceName/ImageType signatures, and documentary evidence of in-phase or fat suppression: **USER**. At least one declared exact signature must match uniquely. Do not infer sequence from pixel appearance or performance. Unknown/ambiguous/contradictory/unsupported sequences: fail closed, record exclusion; no T1/T2 default substitution.

NIfTI cohort sequence documentation: **USER** (document/version, table row or metadata key, exact signature per sequence, acquisition phase/fat-suppression evidence and case-to-sequence table hash). Route uniquely to CT, T1DUAL or T2SPIR; unknown/ambiguous/out-phase sequences are excluded with no fallback. Affine convention/units and intensity scaling provenance: **USER**. CT NIfTI must already contain HU after NIfTI slope/intercept scaling, applied once; MRI must match the frozen signal contract. No guess from filename or appearance.

CT DICOM HU = stored pixels * RescaleSlope + RescaleIntercept. Require trustworthy rescale metadata before external use. Window [-150,250] HU, map linearly to [0,1], then frozen uint16 round-trip round(65535*x)/65535. Native 512x512 contract; other CT geometry rejected pending a pre-run amendment. Body >0.05, largest 8-connected component, holes filled, square crop with 5% margin per side, zero padding. No slice-spacing resampling.

MRI uses stored pixel values as in the frozen pipeline (no CT window); signal-unit/rescale compatibility is **USER/UNVERIFIED**. T1 body: Otsu256, disk3 opening, largest component, fill holes, original square crop with 5% margin. T2 image-only repair: threshold >0.25*Otsu, padded disk5 closing, largest component, hole fill; retain full native frame because development crop excluded anatomy. Per-slice body 1st–99.9th percentiles, clip and scale [0,1]; no per-patient normalization. Constant/empty-body: zero image and empty predictions with flags. No three-slice median.

Grayscale replicated to RGB; bilinear antialiased resize448; CLIP mean [0.48145466,0.4578275,0.40821073], std [0.26862954,0.26130258,0.27577711] exactly once. V12 norm1→qkv value→attention.proj→trunk.norm→drop CLS→L2→fp16→fp32→visual projection768→512→L2. Frozen logit scale 85.2322769165039 multiplied by the sequence scale. F1: bilinear inverse crop, guided radius8/eps0.01/reflect, >= threshold, largest 8-connected component, fill holes, padded disk3 closing. Kidneys: one probability field, split whole components by body-box midpoint, largest per side, then fill/close; no overlap arbitration. Canonical right is image-left. Exact prompts and recipes appended below from the frozen document; hashes in the manifest.

## 5. Comparators — frozen before external run

- V3-base: original M1 15 prompts, no ensemble, V12, no shifts, scale1/threshold0.5, same sequence preprocessing and F1. Frozen Round8 reference identities must be checked; never substitute the P1 STEGO head.
- CT V12 K8+N3+F1: existing CHAOS train16 fit from Round7 CT_448/k8_s0..2, fitted/named on CHAOS only, threshold0.5/radius8/eps0.01; reuse centers, fixed N3 ID and fit temperature. No external refit, renaming, centering or temperature fitting. Report all stored seeds; if fits are identical report that fact, not independent replication. Exact center/fit hashes are in SOURCE_IDENTITIES.json.
- No label-Hungarian or per-image subset selection is a primary comparator. No method is adopted based on this cohort.

## 6. Metrics and uncertainty

Compute TP/FP/FN pooled across the declared slice range separately for each patient/organ. IoU=TP/(TP+FP+FN); Dice=2TP/(2TP+FP+FN). Report native-resolution patient values, arithmetic patient mean, sample SD (ddof1), min/max. Equal patient weights, no pooling patients into one large pixel denominator. If both truth and prediction empty, assign1; if truth empty and prediction nonempty assign0; show absent-organ cases separately. Missing labels are not background. For n<2, SD/CI not estimable; no success conclusion.

MRI four-organ mean: arithmetic mean of four organ scores within each patient, then patient mean/SD; require complete annotation of all four organs. Report each sequence separately. Patient-level percentile bootstrap95 CI with 10000 draws and seed20261015; resample patient vectors jointly across organs and arms. Also report paired mean differences vs each comparator with the same bootstrap patient draws. No slice bootstrap or seed-as-patient replication. These CIs are descriptive; no multiplicity correction is applied. Comparisons do not change the frozen candidate.

Success categories, supplied prospectively by USER (do not infer thresholds from results):
- Transfers: CT liver endpoint/threshold **USER**; MRI four-organ and per-organ floor **USER**; whether using mean or CI lower bound **USER**; required coverage/sequences **USER**.
- Partial: exact lower/upper bounds, per-organ exceptions and sequence conditions **USER**.
- Fails: complementary numeric rule **USER**. Ensure categories are exhaustive and nonoverlapping.
No classification can be produced while these fields are incomplete.

## 7. One-run and stage separation

One pre-registered external run across all locked cases and declared arms; no repeated seed or preprocessing search. Stage A processes image-only inventory, writes masks, image-derived body-presence flags, geometry, input identities and all-arm manifest hashes. Stage B is a separate process and cannot open labels until all arms/cases pass the Stage A seal verification. Annotation-derived ranges are computed only then. No external-derived adjustment of prompts, scale, threshold, intensity, crop, morphology, kidney rule, cohort, or exclusions.

Bug policy: preserve and label the failed run and hash its outputs/logs; document an implementation discrepancy and the correction, with no methodology tuning. Re-run Stage A, reseal, then Stage B for every affected comparison, reporting both attempts and why the original is invalid. A methodology change requires a new registration and is exploratory. No silent overwrite or best-run selection.

## 8. Local-only tooling verification and planning

Round11 surveys all CHAOS series using headers only; tests all 48 signed NIfTI axis permutations on synthetic volumes, and converts three adjacent central slices of patient 1 per sequence to NIfTI. It compares the central slice against DICOM inference, base and shift, with labels disabled: exact voxel/preprocessed-input parity, bitwise masks, probability absolute tolerance 1e-6. Metadata-only feasibility counts series using the frozen exact CHAOS signatures, or prospective USER documentation tables; these counts do not establish licence, completeness or clinical eligibility. Margin is now expressed in mm with M=0, preserving the previous range. Round10 sample-size estimates remain planning-only. All development patients were previously scored.

No external execution until USER fields, metadata and licence eligibility, case list, supported geometry, annotation completeness, minimum n and explicit execution authorization are complete. Real external compatibility remains UNVERIFIED even if local tests pass.

## Appendix: exact frozen source, verbatim (historical; input-adapter amendments above supersede external input restrictions)

# FROZEN V3.1 — base448

**Label-free inference with label-assisted development choices.** These development patients were used repeatedly. All reported development estimates are exploratory. No external evaluation has been run. No gradient training, no STEGO head, no KMeans or cluster naming is used by this dense-map candidate.

Only the base448 mode is the exported pipeline. Shift is evaluated as a diagnostic at default and frozen settings; it is not selected as the exported pipeline. One setting per sequence, shared by its organs.

## Gate-selected settings
| Sequence | Scale multiplier | Threshold | Tuning adopted | All20 choice | Disagreeing folds | OOF gain [99% CI] |
| --- | --- | --- | --- | --- | --- | --- |
| CT | 1.0 | 0.4 | True | {'scale_multiplier': 1.0, 'threshold': 0.4} | 0 | +2.945 [+2.406, +3.410] |
| T1DUAL | 1.0 | 0.5 | False | {'scale_multiplier': 0.5, 'threshold': 0.4} | 0 | +1.231 [-0.050, +2.508] includes 0 |
| T2SPIR | 0.5 | 0.4 | True | {'scale_multiplier': 0.5, 'threshold': 0.4} | 0 | +10.957 [+8.353, +13.582] |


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

Five patient folds use seed 20261015. Inner selection examines nine cells (scale 0.5/1/2 × threshold 0.4/0.5/0.6) on the other 16 patients, maximizing native patient-pooled IoU averaged over patients, then over exactly four MRI organs or CT liver. Ties prefer minimum Manhattan grid distance to (1, 0.5), then higher scale, then higher threshold.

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
