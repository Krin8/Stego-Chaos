# Round 5 — Phase A audit and declared layer sweep

All 20 CT patients and all 20 MRI patients per sequence informed earlier development. All results are exploratory or diagnostic; none is an untouched test estimate.

Declaration SHA256: `b795367f98d32125bfa19d01d38182e5b4c1b2bb90d1fcbcd15977b3d0f57b39`. Original and authorized versions: `declaration_versions.json`. Current-source A2 replay authorization: `A2_AUTHORIZATION.md`. No source, sealed artifact, dataset or checkpoint edits; no training, installs or downloads.

## Phase A findings

| Item | Finding | Severity / status | Evidence |
|---|---|---|---|
| A1 | Sample-SD corrections saved; historical untrained seed0 IoU SD 1.810356 → 2.090419pp; Dice 1.145000 → 1.322132pp. All reported-pair provenance is not recoverable. | Major reporting issue; exhaustive attribution UNVERIFIED | SD_CORRECTIONS.md; SD_GROUP_VALIDATION.md; sd_unique_patient_corrections.tsv; sd_report_mentions.json; historical_metrics.py |
| A2 | 78.360057% pools pixels across patients; 78.208273% averages patient IoUs. The historical table incorrectly calls the latter mean-slice. Current-source replays authorized; historical source identity UNVERIFIED. | Major aggregation/provenance issue | historical_metrics.json; audit/colocated/verify2/builder.py:61–77; control/authorization.json |
| A3 | No VERIFY4 manifest or first-label-read ledger found. Current saved run.py opens validation masks before fitting/prediction. Sealing-before-label-access cannot be established historically. | Major; UNVERIFIED historical seal | manifest_audit.json; audit/ensemble/verify4/run.py:55 |
| A4 | Effective CLI derives singleton liver_clusters from N3 liver_cluster. No label-mapping algorithm in this CLI; imported predict_features can accept mappings from other callers. Unchanged --check passed, five slices, maximum IoU error 0. | Passed with explicit mask exception | a4_retry_static.json; a4_retry_stdout.log; a4_retry_result.json; A4_EXECUTION_NOTE.md |
| A5 | .git logical size 29,717,451,230 bytes; top20 tracked files and proposals recorded. No Git mutation commands. Final Git-internal metadata differences are disclosed in FINAL_INTEGRITY_NOTE.md. | Hygiene; proposals only | initial_state.json; REPO_PROPOSAL.md |
| A6 | All40 series physically ordered; 12 slightly oblique relative to exact axial tolerance. No side reversal detected. | Geometry verified; exact axial assumption flagged | mri_image_audit.py; MRI_ORIENTATION.md; orientation.json |
| A7 | P15 original liver body retention12.2653%, crop retention89.9755%; repaired100% both. Existing repaired K8 seed0 liver IoU0.08693% vs original0%. Retention repair does not resolve missing liver predictions. Intensity/feature/naming causality UNVERIFIED. | Major patient failure | mri_label_diagnostics.py; mri_labeled_patient_diagnostics.json; figures/labeled_P15.png |
| A8 | Above-Otsu exclusion correlates with original left-kidney/spleen crop loss, weakly with liver. Repaired crop coverages constant100%, so those rank correlations are undefined. | Diagnostic, no method change | mask_qa_image_only.json; mask_qa_correlations.json |

Historical 77.96% is liver **IoU after F1 post-processing**, not an F1/Dice score. `frozen_patient_aggregation.json` reconstructs equal-patient statistics after averaging three seeds within each patient: IoU77.962518 ±2.067826%, Dice87.605388 ±1.307811% (sample SD).

## A2 replays

The original saved script loaded masks before prediction. The new wrapper reuses its seed0 fitting/naming/head calculations, saves binary predictions, seals each run, then invokes a separate scorer. Historical source identity remains UNVERIFIED; no claim is made that the saved file is the historical revision. Failed wrapper executions are preserved. CONTROL_SCORING_NOTE.md records the float-to-bool scoring bug and fresh Stage-A/Stage-B reruns.

| Replay | Mean patient IoU ± sample SD | Mean Dice ± sample SD | All-pixel pooled IoU |
|---|---:|---:|---:|
| replay3 | 78.207155 ± 2.089986 | 87.759434 ± 1.321870 | 78.358901 |
| replay4 | 78.207155 ± 2.089986 | 87.759434 ± 1.321870 | 78.358901 |

Difference: 0.000000000pp. Prediction arrays bit-identical: True; centers bit-identical: True. Gate passed: True. Producer: control_compare.py, control_replay_stage_b_v2.py. Each per-run stageA_manifest.json/ledger and stageB_ledger.json records timestamps and hashes.

## A7/A8 MRI diagnostics

Image-only montage/histograms were saved and sealed before the labeled diagnostic. Fixed rule: patients15,1,2; eight evenly spaced physical-order slices, independent of labels/predictions. Exact selections: montage_selection.json. Image-only seal: `991da05f7ce8cc4ef9573fd6618c5ae3b0a57b8ad17a5e9fd8144fc6cce09e96`.

Figures: figures/image_only_montage.png, figures/image_only_histograms.png, figures/labeled_P15.png, figures/labeled_P1.png, figures/labeled_P2.png. Every T2 slice liver TP/FP/FN/IoU/Dice: mri_labeled_slice_diagnostics.json. Empty truth AND empty prediction uses sliceIoU1; therefore empty slices must not be interpreted as liver detection. Patient pooled IoU is not inflated by these empty slices.

P15 images have different raw/normalized intensity histograms from the two fixed references, but these observations do not isolate acquisition intensity versus feature semantics versus N3 naming. Its headers satisfy axial orientation; gross orientation reversal is not supported. The repaired prediction mostly misses the liver despite full retention. This is not evidence that normalization alone causes failure.

| Organ | Old mask exclusion vs crop coverage Spearman rho | Old exclusion vs body retention rho | Repaired crop correlation |
|---|---:|---:|---|
| liver | -0.081203 | -0.132331 | Undefined: constant coverage |
| right_kidney | -0.263555 | -0.242105 | Undefined: constant coverage |
| left_kidney | -0.763910 | -0.704024 | Undefined: constant coverage |
| spleen | -0.665663 | -0.687218 | Undefined: constant coverage |

Per-patient image-only QA and coverage: mask_qa_image_only.json, mri_labeled_patient_diagnostics.json. Correlations use20patients; no QA threshold or pipeline choice is fitted from these diagnostics.

## Phase B

See completed Phase B tables below. All LOPO predictions sealed before layer scoring.

## Label-use ledger

| Step | Labels / patients | Permitted use and timing | Evidence |
|---|---|---|---|
| A1 | Stored historical per-patient score/count JSONs, various prior cohorts | Reporting corrections only; no new mask files | sd_scope.json; historical_metrics.py |
| A2 Stage A | None | Label-free fitting, naming, prediction, then per-run hash seal | control/replay*/stageA_ledger.json and stageA_manifest.json |
| A2 Stage B | CT validation5,6,8,30; cached mask arrays physically include all2341 slices, scorer indexes only472validation slices | Explicit user exception; each replay scores its own sealed predictions | control/replay*/stageB_ledger.json |
| A4 | CT_5_0048, CT_6_0047, CT_8_0059, CT_30_0139, CT_5_0095 | Explicit user exception; static inspection first, unchanged --check; scoring only | a4_retry_result.json exact paths/timestamps |
| A6, A7 image-only, A8 image-only | None | DICOM headers/pixels, body masks and histograms; image_only_seal precedes MRI label diagnostics | mri_image_ledger.json; image_only_seal.json |
| A7/A8 labeled step | T2SPIR all20patients,492slice PNG masks | Existing-prediction scoring and coverage diagnostics only; metadata schema preview after image-only inspection separately disclosed | mri_label_ledger.json |
| Phase B | See final ledger below | Scoring only after each shared prediction seal | phaseB/*label_ledger.json |

## Integrity and UNVERIFIED

The corrected lstat comparison found zero changed/missing files among145659 pre-existing paths, including Git files; see integrity_phaseA_corrected.json. Initial stat-vs-lstat wrapper mismatch is disclosed in INTEGRITY_NOTE.md. Prior seals checked in prior_seal_verification.json have no content mismatches (named output/script entries). Dependencies outside those manifest dictionaries and unlisted historical files are covered by metadata comparison, not a new full-content hash. Final integrity check is recorded in integrity_final.json. Historical VERIFY4 seal/first-label-read chronology and original untrained source identity remain UNVERIFIED. Every report SD without recoverable observations/producer linkage remains UNVERIFIED. Phase B effectiveness is assessed only by the declared exploratory gates below.

## Execution checkpoint (completed)

Phase A current-source replay gate passed: identical centers and prediction bytes; both mean patient IoU 78.207155%, all-pixel pooled IoU78.358901%. Phase B extraction sealed; all8variants,2341slices, CPU2threads. Timing16slices1.844921s; projected269.935016s. B12 existing-cache first8 comparison max absolute difference0.0; project-helper difference5.960464e-7. Evidence: control/comparison.json and phaseB/timing.json. All 128 LOPO fits completed and sealed before selection scoring. B3 and B4 completed under their separate shared prediction seals; final_label_chronology.json verifies first recorded mask reads followed the seals.

Additional A4 finding: see A4_NAMING_HELPER_FINDING.md. The optional package naming rebuild uses clipped pseudo-HU at name_clusters.py:85–88 and is not equivalent to canonical raw-DICOM N2. This helper was not executed; saved-metadata --check and the declared canonical Phase B naming path are separate.


## Phase B completed results

All Phase B masks remained closed until `phaseB/all_lopo_sealed.json`. No gradient training. All results remain exploratory. The controlled B12 uses body-token fitting and patient-held-out naming, so it is not the historical all-token train16→val4 baseline.

Extraction seal SHA256: `291a0544654aa1b510c82bd0e5cdf4fd20271fcbe9f3ed93a9493704890503af`. All-fold prediction seal SHA256: `9d783ec3504994998c02135874cfbccb5221f2422fab7332cb9a0ab5f5e92041`.

### B1 label-free descriptors

| Variant | Effective rank | Cross-image body-mean cosine | Patch/body-mean cosine |
|---|---:|---:|---:|
| B6 | 104.181421 | 0.915758 | 0.518088 |
| B7 | 104.713546 | 0.915693 | 0.545210 |
| B8 | 106.228763 | 0.851440 | 0.557675 |
| B9 | 97.043972 | 0.811394 | 0.608116 |
| B10 | 60.600491 | 0.824172 | 0.662238 |
| B11 | 44.315318 | 0.861892 | 0.699947 |
| B12 | 43.174486 | 0.877232 | 0.783794 |
| V12 | 21.224501 | 0.907639 | 0.792236 |

Producer: descriptors_phase_b.py; phaseB/descriptors.json defines population/normalization and supplies the full PCA spectrum. Descriptor rank correlations with layer-selection IoU are diagnostic, not selection criteria.

| Descriptor | Spearman rho with selection IoU |
|---|---:|
| effective_rank | -0.8095238095238096 |
| mean_cross_image_cosine | -0.38095238095238104 |
| mean_patch_to_body_mean_cosine | 0.9047619047619048 |

### B2 CT16-patient LOPO

Primary224 F1 pooled-pixel metrics per patient, then equal-patient mean±sample SD. Abstentions scored as empty masks. Conditional means omit only folds where N3 abstains; both are reported without selecting between them.

| Variant | IoU mean ± SD % | Dice mean ± SD % | N3 abstentions | Conditional IoU / Dice % (n) | Gain vs B12 pp [99% CI] |
|---|---:|---:|---:|---|---|
| B6 | 62.4719 ± 6.4057 | 76.7153 ± 5.0533 | 0/16 | 62.4719 / 76.7153 (16) | -10.2660 [-15.1600, -6.1934] |
| B7 | 64.6525 ± 6.1926 | 78.3658 ± 4.7206 | 0/16 | 64.6525 / 78.3658 (16) | -8.0855 [-11.9597, -4.5384] |
| B8 | 67.1296 ± 3.5811 | 80.2811 ± 2.5545 | 0/16 | 67.1296 / 80.2811 (16) | -5.6083 [-8.0924, -3.0245] |
| B9 | 70.9343 ± 3.1603 | 82.9580 ± 2.1881 | 0/16 | 70.9343 / 82.9580 (16) | -1.8037 [-3.8348, 0.6397] |
| B10 | 76.4901 ± 3.9058 | 86.6261 ± 2.5606 | 0/16 | 76.4901 / 86.6261 (16) | 3.7521 [-0.0942, 7.7440] |
| B11 | 76.4759 ± 5.0181 | 86.5796 ± 3.3976 | 0/16 | 76.4759 / 86.5796 (16) | 3.7379 [2.0965, 5.1298] |
| B12 | 72.7379 ± 4.8772 | 84.1303 ± 3.3035 | 0/16 | 72.7379 / 84.1303 (16) | 0.0000 [0.0000, 0.0000] |
| V12 | 79.8846 ± 2.1479 | 88.8029 ± 1.3158 | 0/16 | 79.8846 / 88.8029 (16) | 7.1467 [4.6313, 9.6387] |

Highest mean: **V12**. Acceptance rule passed: **True**. Selected: **V12**. Paired bootstrap10000patient resamples, seed20261012, percentile99%CI;95%also in JSON. Producer: phase_b_score.py. All per-patient, native and hard-assignment scores: phaseB/selection_results.json.

### B3 confirmation

| Variant | Patient | IoU % | Dice % | N3 abstained |
|---|---|---:|---:|---|
| B12 | 5 | 74.0122 | 85.0655 | False |
| B12 | 6 | 75.0666 | 85.7577 | False |
| B12 | 8 | 66.9710 | 80.2187 | False |
| B12 | 30 | 69.7611 | 82.1874 | False |
| V12 | 5 | 81.5081 | 89.8121 | False |
| V12 | 6 | 81.4015 | 89.7473 | False |
| V12 | 8 | 77.7903 | 87.5079 | False |
| V12 | 30 | 79.5539 | 88.6128 | False |

Confirmation passed: True; mean gain8.6107pp,99%CI[6.625173936991763, 10.562659245539125]; patients dropping>3pp: 0. Producer: phase_b_confirmation_score.py; phaseB/confirmation_results.json. All confirmation predictions sealed together before scoring.

### B4 MRI transfer

| Sequence / frame | Variant / naming | Organ | IoU mean ± SD % | Dice mean ± SD % | Abstention % | Conditional n / IoU / Dice |
|---|---|---|---:|---:|---:|---|
| T1DUAL / original | B12 / N1 | left_kidney | 4.0126 ± 1.5633 | 7.6745 ± 2.8765 | 0.0000 | 20 / 4.0126 / 7.6745 |
| T1DUAL / original | B12 / N1 | liver | 34.8403 ± 9.6187 | 50.9385 ± 10.9182 | 0.0000 | 20 / 34.8403 / 50.9385 |
| T1DUAL / original | B12 / N1 | right_kidney | 3.6687 ± 3.1199 | 6.9123 ± 5.7864 | 0.0000 | 20 / 3.6687 / 6.9123 |
| T1DUAL / original | B12 / N1 | spleen | 0.5517 ± 0.7679 | 1.0865 ± 1.4982 | 0.0000 | 20 / 0.5517 / 1.0865 |
| T1DUAL / original | B12 / N3 | left_kidney | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 100.0000 | 0 / undefined / undefined |
| T1DUAL / original | B12 / N3 | liver | 34.8403 ± 9.6187 | 50.9385 ± 10.9182 | 0.0000 | 20 / 34.8403 / 50.9385 |
| T1DUAL / original | B12 / N3 | right_kidney | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 100.0000 | 0 / undefined / undefined |
| T1DUAL / original | B12 / N3 | spleen | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 100.0000 | 0 / undefined / undefined |
| T1DUAL / original | V12 / N1 | left_kidney | 2.9331 ± 1.3609 | 5.6671 ± 2.5473 | 0.0000 | 20 / 2.9331 / 5.6671 |
| T1DUAL / original | V12 / N1 | liver | 42.9546 ± 16.8109 | 58.0925 ± 18.0207 | 0.0000 | 20 / 42.9546 / 58.0925 |
| T1DUAL / original | V12 / N1 | right_kidney | 2.7384 ± 2.4934 | 5.2229 ± 4.6838 | 0.0000 | 20 / 2.7384 / 5.2229 |
| T1DUAL / original | V12 / N1 | spleen | 0.1817 ± 0.3190 | 0.3608 ± 0.6325 | 0.0000 | 20 / 0.1817 / 0.3608 |
| T1DUAL / original | V12 / N3 | left_kidney | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 100.0000 | 0 / undefined / undefined |
| T1DUAL / original | V12 / N3 | liver | 42.9546 ± 16.8109 | 58.0925 ± 18.0207 | 0.0000 | 20 / 42.9546 / 58.0925 |
| T1DUAL / original | V12 / N3 | right_kidney | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 100.0000 | 0 / undefined / undefined |
| T1DUAL / original | V12 / N3 | spleen | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 100.0000 | 0 / undefined / undefined |
| T2SPIR / original | B12 / N1 | left_kidney | 0.0366 ± 0.0649 | 0.0732 ± 0.1296 | 0.0000 | 20 / 0.0366 / 0.0732 |
| T2SPIR / original | B12 / N1 | liver | 42.6388 ± 17.3120 | 57.5450 ± 19.6660 | 0.0000 | 20 / 42.6388 / 57.5450 |
| T2SPIR / original | B12 / N1 | right_kidney | 0.0062 ± 0.0169 | 0.0124 ± 0.0338 | 0.0000 | 20 / 0.0062 / 0.0124 |
| T2SPIR / original | B12 / N1 | spleen | 2.9148 ± 1.8661 | 5.6038 ± 3.5178 | 0.0000 | 20 / 2.9148 / 5.6038 |
| T2SPIR / original | B12 / N3 | left_kidney | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 100.0000 | 0 / undefined / undefined |
| T2SPIR / original | B12 / N3 | liver | 42.6388 ± 17.3120 | 57.5450 ± 19.6660 | 0.0000 | 20 / 42.6388 / 57.5450 |
| T2SPIR / original | B12 / N3 | right_kidney | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 100.0000 | 0 / undefined / undefined |
| T2SPIR / original | B12 / N3 | spleen | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 100.0000 | 0 / undefined / undefined |
| T2SPIR / original | V12 / N1 | left_kidney | 1.9328 ± 1.7897 | 3.7351 ± 3.4347 | 0.0000 | 20 / 1.9328 / 3.7351 |
| T2SPIR / original | V12 / N1 | liver | 46.9811 ± 15.0882 | 62.2510 ± 17.4512 | 0.0000 | 20 / 46.9811 / 62.2510 |
| T2SPIR / original | V12 / N1 | right_kidney | 0.3826 ± 0.6890 | 0.7534 ± 1.3464 | 0.0000 | 20 / 0.3826 / 0.7534 |
| T2SPIR / original | V12 / N1 | spleen | 1.1340 ± 0.9187 | 2.2273 ± 1.7808 | 0.0000 | 20 / 1.1340 / 2.2273 |
| T2SPIR / original | V12 / N3 | left_kidney | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 100.0000 | 0 / undefined / undefined |
| T2SPIR / original | V12 / N3 | liver | 46.9811 ± 15.0882 | 62.2510 ± 17.4512 | 0.0000 | 20 / 46.9811 / 62.2510 |
| T2SPIR / original | V12 / N3 | right_kidney | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 100.0000 | 0 / undefined / undefined |
| T2SPIR / original | V12 / N3 | spleen | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 100.0000 | 0 / undefined / undefined |
| T2SPIR / repaired | B12 / N1 | left_kidney | 0.0184 ± 0.0683 | 0.0366 ± 0.1361 | 0.0000 | 20 / 0.0184 / 0.0366 |
| T2SPIR / repaired | B12 / N1 | liver | 54.7637 ± 17.1841 | 68.7915 ± 19.0444 | 0.0000 | 20 / 54.7637 / 68.7915 |
| T2SPIR / repaired | B12 / N1 | right_kidney | 0.0076 ± 0.0309 | 0.0152 ± 0.0617 | 0.0000 | 20 / 0.0076 / 0.0152 |
| T2SPIR / repaired | B12 / N1 | spleen | 22.3850 ± 9.0708 | 35.6774 ± 12.9075 | 0.0000 | 20 / 22.3850 / 35.6774 |
| T2SPIR / repaired | B12 / N3 | left_kidney | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 100.0000 | 0 / undefined / undefined |
| T2SPIR / repaired | B12 / N3 | liver | 54.7637 ± 17.1841 | 68.7915 ± 19.0444 | 0.0000 | 20 / 54.7637 / 68.7915 |
| T2SPIR / repaired | B12 / N3 | right_kidney | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 100.0000 | 0 / undefined / undefined |
| T2SPIR / repaired | B12 / N3 | spleen | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 100.0000 | 0 / undefined / undefined |
| T2SPIR / repaired | V12 / N1 | left_kidney | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 0.0000 | 20 / 0.0000 / 0.0000 |
| T2SPIR / repaired | V12 / N1 | liver | 59.7184 ± 14.6812 | 73.4661 ± 15.2263 | 0.0000 | 20 / 59.7184 / 73.4661 |
| T2SPIR / repaired | V12 / N1 | right_kidney | 0.0064 ± 0.0210 | 0.0127 ± 0.0420 | 0.0000 | 20 / 0.0064 / 0.0127 |
| T2SPIR / repaired | V12 / N1 | spleen | 10.3522 ± 4.4868 | 18.4740 ± 7.4714 | 0.0000 | 20 / 10.3522 / 18.4740 |
| T2SPIR / repaired | V12 / N3 | left_kidney | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 100.0000 | 0 / undefined / undefined |
| T2SPIR / repaired | V12 / N3 | liver | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 100.0000 | 0 / undefined / undefined |
| T2SPIR / repaired | V12 / N3 | right_kidney | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 100.0000 | 0 / undefined / undefined |
| T2SPIR / repaired | V12 / N3 | spleen | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | 100.0000 | 0 / undefined / undefined |

Producer: mri_transfer_stage_b.py; phaseB/mri_results.json contains all per-patient metrics, paired95/99%CIs, hard assignment,224secondary, and optimistic cohort-label IoU-optimal hard-subset diagnostics. These diagnostic subsets never enter N1/N3 predictions.

## Final Phase B label-use ledger

| Stage | Label access | Evidence |
|---|---|---|
| Extraction / descriptors / LOPO fitting and naming | No masks; held patient excluded from fit and naming | Per-fold ledger.json; extraction_ledger.json; descriptor_ledger.json |
| CT LOPO scoring |16train patients, each held out from its own fit; all fold predictions sealed first | selection_label_ledger.json |
| CT confirmation | Scoring only after shared prediction seal; diagnostic label mapping separately recorded | confirmation_label_ledger.json |
| MRI transfer | Scoring only after shared prediction seal; diagnostic label mapping separately recorded | mri_label_ledger.json |

## Final limits

Historical source identity and VERIFY4 seal chronology remain UNVERIFIED. Reporting-SD corrections without unique producer/per-patient provenance remain UNVERIFIED. Correlations are observational and do not establish why P15 fails. All patients informed earlier choices. No external acquisition cohort or untouched test set was evaluated.

Completion record: {'timestamp': '2026-10-12T03:40:20.880052+00:00', 'status': 'B1-B4 complete'}. Final check: integrity_final.json, qualified by FINAL_INTEGRITY_NOTE.md and integrity_qualified.json. Prior sealed-content rechecks: prior_seal_verification_final.json. Scientific-file metadata is unchanged; Git-internal metadata is not fully unchanged.

The initial SD inventory includes four mixed-method/seed groups with repeated patient IDs. These are not valid patient-SD corrections and are excluded from sd_unique_patient_corrections.tsv; see SD_GROUP_VALIDATION.md. The first failed A2 scorer lacked a serialized read ledger; reconstructed file/index access and the exact timestamp limitation are recorded in control/failed_scoring_ledger_note.json.

## Detailed tables and interpretation

See [RESULT_TABLES.md](RESULT_TABLES.md) for the CT per-patient LOPO table, confirmation summaries, MRI paired confidence intervals, optimistic subset diagnostics, exact naming decisions and seal/read chronology. The full-resolution and secondary hard-assignment tables remain in the cited machine-readable outputs.

V12 passes the declared CT selection and confirmation gates. MRI transfer is mixed: native liver IoU improves under the original T1/T2 preprocessing, but repaired-T2 N3 abstains for liver in V12, producing zero. N1-only improved repaired-T2 liver scoring does not rescue the declared N3 result. N3 abstains on both kidneys and spleen for both variants in all three MRI conditions; conditional scores there are undefined (n=0), not successful zero-error predictions. No alternative was selected on these MRI scores.

A4 optional naming-helper limitations are in A4_NAMING_HELPER_FINDING.md; label-ledger scope qualifications are in LABEL_LEDGER_SCOPE.md. Historical source identity and historical VERIFY4 chronology remain UNVERIFIED. No additional data or parameter tuning was introduced.

## Final integrity qualification

See FINAL_INTEGRITY_NOTE.md: zero changed or missing pre-existing scientific-file paths; all 12 recorded dependency hashes match. Git revision unchanged, but 27,141 Git object timestamps differ and one internal capture reference is absent. Cause UNVERIFIED. No restoration or Git mutation was attempted. Earlier sealed scientific outputs are checked separately by content hash in prior_seal_verification_final.json.

Final earlier-seal content verification: 1226 named output/script entries across five manifests, zero mismatches (check_prior_seals_final.py; prior_seal_verification_final.json). Current audit seal: [round5_manifest.json](round5_manifest.json); its SHA-256 is in [round5_manifest.sha256](round5_manifest.sha256). The manifest excludes itself and incidental compiler/font caches.
