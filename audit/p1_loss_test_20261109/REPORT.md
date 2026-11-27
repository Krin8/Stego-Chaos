# P1 feature-relation preservation loss: result

## Verdict

The tested addition **did not help**. With the clean-teacher P1 control held fixed, adding a small cosine-Gram preservation loss kept the trained codes non-collapsed and left the raw N2-selected hard K8 mask at about 70 IoU, but the deployed soft-score + F1 result fell to 46.65 IoU on the four internal held-out development patients. The same four patients scored 86.49 with the clean-teacher control. This is a large regression, not evidence that the loss needs more training.

## What was tested

One fresh seed-0 run, 500 batches, on the pre-existing fit12/internal-holdout4 split. The additional term matches 121 sampled within-image cosine-similarity relationships between normalized frozen B12 tokens and normalized student codes:

`L_total = L_STEGO(clean teacher) + 0.0587417893 * L_keep`.

The coefficient was fixed before training at 10% of the STEGO objective's initial gradient norm on the nonlinear branch. Calibration was label-free: STEGO gradient norm 0.3962569, unweighted `L_keep` gradient norm 0.6745740, optimizer steps 0, masks opened 0. The source is the audit-only `experiment.py`; the project training source was not changed.

| Monitor | Init | Batch 500 |
|---|---:|---:|
| Code standard deviation | 0.04109 | 0.10627 |
| Cross-image code cosine | 0.86048 | 0.06987 |
| Cluster entropy | 1.99672 | 2.00109 |
| Active K8 clusters (usage ≥1%) | 8/8 | 8/8 |
| Collapse detected | No | No |

Final cluster usage at batch 500 was `[15.26%, 7.05%, 9.72%, 11.72%, 23.13%, 6.02%, 13.62%, 13.49%]`. Thus collapse does not explain the poor soft-mask score.

## Main results

Patient means and sample SD (`ddof=1`); IoU and Dice are percentages. Thresholds were selected on the 12 fit patients by patient-mean pooled native-resolution IoU, from the fixed grid. The selected threshold for the new arm was 0.50, the upper edge of that grid. No grid extension was attempted.

| Frame | Cohort | Arm | Selected threshold | Liver IoU | Liver Dice |
|---|---|---|---:|---:|---:|
| Native 512 | Fit12 | Frozen B12 | 0.30 | 85.939 ± 1.868 | 92.428 ± 1.079 |
| Native 512 | Fit12 | Original P1 control | 0.20 | 85.330 ± 2.244 | 92.070 ± 1.310 |
| Native 512 | Fit12 | Clean-teacher P1 | 0.25 | 85.976 ± 1.812 | 92.450 ± 1.045 |
| Native 512 | Fit12 | Clean-teacher + `L_keep` | **0.50** | **43.472 ± 13.794** | **59.505 ± 12.470** |
| Native 512 | Internal holdout4 | Frozen B12 | 0.30 | 86.085 ± 2.043 | 92.512 ± 1.168 |
| Native 512 | Internal holdout4 | Original P1 control | 0.20 | 85.975 ± 1.730 | 92.452 ± 0.998 |
| Native 512 | Internal holdout4 | Clean-teacher P1 | 0.25 | 86.492 ± 2.066 | 92.747 ± 1.180 |
| Native 512 | Internal holdout4 | Clean-teacher + `L_keep` | **0.50** | **46.653 ± 13.534** | **62.799 ± 11.919** |
| 224 | Fit12 | Frozen B12 | 0.30 | 85.934 ± 1.862 | 92.425 ± 1.076 |
| 224 | Fit12 | Original P1 control | 0.20 | 85.324 ± 2.244 | 92.066 ± 1.310 |
| 224 | Fit12 | Clean-teacher P1 | 0.25 | 85.975 ± 1.794 | 92.450 ± 1.035 |
| 224 | Fit12 | Clean-teacher + `L_keep` | **0.50** | **43.474 ± 13.793** | **59.507 ± 12.469** |
| 224 | Internal holdout4 | Frozen B12 | 0.30 | 86.093 ± 2.050 | 92.517 ± 1.172 |
| 224 | Internal holdout4 | Original P1 control | 0.20 | 85.956 ± 1.743 | 92.440 ± 1.006 |
| 224 | Internal holdout4 | Clean-teacher P1 | 0.25 | 86.482 ± 2.045 | 92.741 ± 1.169 |
| 224 | Internal holdout4 | Clean-teacher + `L_keep` | **0.50** | **46.658 ± 13.551** | **62.803 ± 11.932** |

At fixed threshold 0.30, the new arm scored 24.039 ± 3.594 IoU / 38.637 ± 4.637 Dice on Fit12 and 23.934 ± 4.259 / 38.484 ± 5.419 on holdout4 (native). The poor result is therefore not rescued by the fixed operating point.

### Hard K8 assignment versus F1

The new arm's K8/N2 hard prediction scored 68.469 ± 3.369 IoU / 81.240 ± 2.403 Dice on Fit12 and 69.710 ± 3.432 / 82.116 ± 2.376 on holdout4 at native resolution. At 224 it scored 68.464 ± 3.392 / 81.236 ± 2.420 and 69.687 ± 3.387 / 82.101 ± 2.345, respectively. The selected N2 cluster was cluster 1 (area 13.83%, body-normalized centroid x=0.3648, y=0.4291, mean HU 133.88).

For the same sealed predictions, mean per-slice foreground area was 17,702 pixels for the hard mask, 44,690 pixels for F1 at threshold 0.50 (2.52× the hard area), and 82,734 pixels at 0.30 (4.67×). This label-free area check plus the hard/F1 score gap points to excessive expansion in the soft-score/F1 branch. The exact contribution of softmax calibration versus guided filtering remains unverified; no parameter was changed to investigate it.

On holdout patients 2, 18, 23 and 27, the new arm's selected-threshold IoUs were 65.918, 45.641, 35.212 and 39.839. The clean-teacher scores were 89.380, 84.590, 86.424 and 85.576. The paired difference averaged −39.840 points; 0/4 internal holdout patients improved. On Fit12, it was 0/12 improved versus clean teacher (mean paired difference −42.504 points).

The clean-teacher-only result remains a small exploratory gain on this repeated internal split: 86.492 versus 85.975 for original P1 and 86.085 for frozen B12. The added preservation term erased that performance. These are the historical train patients and internal holdouts, not an untouched test cohort.

## Stage and label audit

- Training, calibration, K8 fitting, N2 naming and prediction generation opened zero masks.
- The first image-only seal (`predict_preserve/seal.json`, SHA-256 `8d4a5877…`) is **superseded and unscored**: its first predictor mistakenly fed windowed 0–1 values into the raw-HU N2 rule, so N2 abstained. That predictor and seal are preserved. The corrected v2 predictor reads N2 HU from the original DICOM path and writes a separate seal.
- A failed correction attempt stopped on a preprocessed PNG being passed to the DICOM reader; it created no prediction seal and opened no masks.
- The corrected v2 Stage A seal has 1,869 predictions: 1,320 Fit12 slices and 549 internal-holdout slices. All prediction-file digests were verified before Stage B. Original validation patients 5, 6, 8 and 30 were excluded.
- Primary Stage B opened the 1,869 training masks once. Fit12 masks selected the threshold; `thresholds_before_holdout.json` and its SHA-256 (`4c0e7cc2…`) were written before the holdout scoring loop. Holdout masks were then opened for scoring.
- A supplementary pass reopened the same 1,869 masks to recover hard-mask Dice and the 224 hard metrics omitted from the first summary. It made no threshold choice and changed no prediction. Every mask path and purpose is listed in `score_reads.jsonl` and `score_hard_supplement_reads.jsonl`.
- Total Stage B label file-open operations: 3,738 (1,869 unique masks, each opened twice across the two logged scoring passes). No validation-patient label was opened.

## Unverified and decision

- One training seed and four repeated internal held-out patients; the observed failure needs replication only if a revised loss is proposed.
- The exact reason the soft score expands beyond the hard selected-cluster region has not been isolated between softmax confidence and guided filtering.
- The selected 0.50 operating point is at the edge of the declared grid; no retuning beyond the grid was performed.
- This candidate should **not** replace the clean-teacher P1 or frozen B12 pipeline. The tested feature-relation preservation term is rejected for the current F1 readout. No source code, dataset, existing cache, or existing checkpoint was modified.

## Key artifacts

- Protocol SHA-256: `9352808216ec922b7b7e65fc256deb50d531cb15bde0618d48eb83222da34cf9`.
- Calibration: `calibration.json`.
- Training checkpoint and monitors: `preserve/final.pt`, `preserve/complete.json`, `preserve/train.jsonl`.
- Corrected predictions: `predict_preserve_v2/seal.json` and `predict_preserve_v2/predictions/`.
- Fit-only threshold and digest: `thresholds_before_holdout.json`, `thresholds_before_holdout.sha256`.
- Scores: `scores.json`, `hard_metrics.json`, `patients.csv`.
- Label-free prediction-area summary: `area_summary.json`.
- Label ledger: `score_reads.jsonl`, `score_hard_supplement_reads.jsonl`.
- Commands and hashes: `commands.txt`, `inputs.json`, `MANIFEST.json`.
