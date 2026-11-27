# External evaluation plan — prepared only, not executed

Freeze V3-base at448 before acquiring/scoring an external cohort. No adaptation, prompt selection, threshold selection or model fitting. Report all organs and failures separately by sequence; no retrospective sample exclusions. V3-shift is not selected for this single-run external plan. External data have NOT been accessed.

## Licence and governance checklist (all UNVERIFIED until a cohort is identified)
- [ ] Identify cohort, release/version, source URL and official licence text; retain checksum and retrieval date.
- [ ] Verify research use, redistribution restrictions, attribution and model-output publication permissions; no assumption that public access is a licence.
- [ ] Verify de-identification, lawful access, consent/governance and any data-use agreement.
- [ ] Check independence from CHAOS, BiomedCLIP pretraining where ascertainable, and earlier development patients.
- [ ] Predeclare inclusion/exclusion by modality/sequence and image geometry, not segmentation quality.

## Image and label conversion checklist
Image-only manifest: schema1, explicit permission/orientation/geometry confirmations, images array containing sample_id, patient, sequence (CT/T1DUAL/T2SPIR), dicom path. Separate label index keyed by sample_id, with mask path and explicit organ_codes. Never include mask paths in the image manifest. Verify label completeness and organ definitions, including right/left kidney conventions, reviewer provenance and whether unlabeled organs are truly absent. The supplied evaluator assumes a complete single-label mask for every declared organ; incomplete labels must be rejected, not treated as background. Keep patient identifiers pseudonymous; check duplicate series and physical slice ordering before inference. T1 must be in-phase; exclude out-phase. T2 must be fat-suppressed/SPIR-compatible; reject unknown sequence instead of treating every MR acquisition identically.

CT: RescaleSlope/Intercept→HU→clip[-150,250]→round(65535*x)/65535; current frozen converter requires512×512. Do not silently resize other native CT frames. Body crop by the frozen threshold. T1: native MR stored intensities, original Otsu/opening/body crop, body1–99.9 percentiles. T2: repaired body rule for percentile estimation, full native frame padded to square, no crop. Native orientation must already have patient-right on image-left; anterior must be image-top. Any necessary orientation conversion must be defined from DICOM direction cosines and applied identically to images and labels before this frozen runner; it is not implemented automatically. Validate image/mask slice correspondence physically, not list rank. Nearest interpolation for any label geometry conversion; no resampling to improve results.

Model input448, own mean/std once, V12 value path, model visual projection,15baseprompts, original CLIP scale, F1 unchanged. Kidney connected components use the image-only body-box midpoint. Scoring is after the prediction seal only. Report pooled per-patient IoU/Dice, mean±sampleSD across patients, minimum/maximum, cohort composition and failures; never combine CT/MR cohorts into a headline metric.

## Exact single-run command (DO NOT RUN until cohort/contract checks are complete)
From the repository root, after preparing the two separate indices **inside audit/round8/external_input/**:

```sh
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 \
python3 audit/round8/external_eval.py \
  --images audit/round8/external_input/images.json \
  --labels audit/round8/external_input/labels.json \
  --output audit/round8/external_single_run
```

The controller starts an image-only subprocess; that subprocess seals native F1 predictions. A separate scoring subprocess verifies the seal before opening labels. It rejects an existing output folder. Local dependencies/model weights and referenced pure-function source files remain required; no installs/downloads occur. The exact environment and source hashes are recorded in the Round8 manifest.

The only permitted test in Round8 is:
```sh
python3 audit/round8/external_eval.py --dry-run \
  --images audit/round8/external_images.template.json \
  --output audit/round8/external_dry_run
```
This checks CLI/schema/output handling with an empty image inventory. It opens no image or label pixels, does not load the model and is NOT an end-to-end external inference validation. External licence, label compatibility, geometry, execution and generalization remain UNVERIFIED. No external evaluation was run.
