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
