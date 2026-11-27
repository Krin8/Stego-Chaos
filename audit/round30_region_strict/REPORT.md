# Round 30 · Strict spleen-region clustering

**ADVANCES.** Calibration selected one shared K=32 for all folds and both fits (grid edge: True). On 103 evaluation cases the combined map changed spleen IoU by +33.122 points (paired 99% CI +30.069 to +36.060) and liver IoU by +1.633 points versus whole-frame A0 at the same K. The required spleen gain is 15 points with positive lower bound; allowable liver loss is one point. Primary U1, outer-training M-A. Patient-mean IoU/Dice, native 512×512 resolution, every third canonical DEV slice throughout.

## Shared-K comparison · sampled slices
| K | Render | Mapping | Map | Liver IoU | Liver Dice | Spleen IoU | Spleen Dice | Overlap voxels |
|---:|---|---|---|---:|---:|---:|---:|---:|
| 32 | U1 | MA | A0 | 62.03 | 76.13 | 7.90 | 13.56 | 0 |
| 32 | U1 | MA | combined | 63.66 | 77.34 | 41.03 | 56.79 | 820064 |
| 32 | U1 | MD | A0 | 62.03 | 76.13 | 10.88 | 18.60 | 0 |
| 32 | U1 | MD | combined | 63.66 | 77.34 | 41.03 | 56.79 | 820064 |
| 32 | U2 | MA | A0 | 66.25 | 79.24 | 9.04 | 14.98 | 0 |
| 32 | U2 | MA | combined | 68.40 | 80.75 | 49.66 | 64.51 | 978303 |
| 32 | U2 | MD | A0 | 66.25 | 79.24 | 12.29 | 20.41 | 0 |
| 32 | U2 | MD | combined | 68.40 | 80.75 | 49.66 | 64.51 | 978303 |
| 48 | U1 | MA | A0 | 53.05 | 68.50 | 20.93 | 33.53 | 0 |
| 48 | U1 | MA | combined | 53.09 | 68.53 | 52.56 | 67.88 | 38850 |
| 48 | U1 | MD | A0 | 55.92 | 70.92 | 20.93 | 33.53 | 0 |
| 48 | U1 | MD | combined | 56.00 | 70.99 | 52.56 | 67.88 | 68332 |
| 48 | U2 | MA | A0 | 57.08 | 71.77 | 24.84 | 38.27 | 0 |
| 48 | U2 | MA | combined | 57.11 | 71.79 | 64.98 | 77.60 | 28769 |
| 48 | U2 | MD | A0 | 59.91 | 74.05 | 24.84 | 38.27 | 0 |
| 48 | U2 | MD | combined | 59.98 | 74.11 | 64.98 | 77.60 | 52853 |
| 64 | U1 | MA | A0 | 41.05 | 57.04 | 20.23 | 32.54 | 0 |
| 64 | U1 | MA | combined | 41.08 | 57.07 | 52.14 | 67.66 | 24777 |
| 64 | U1 | MD | A0 | 59.00 | 73.66 | 20.43 | 32.86 | 0 |
| 64 | U1 | MD | combined | 59.06 | 73.71 | 52.14 | 67.66 | 49229 |
| 64 | U2 | MA | A0 | 44.20 | 59.96 | 23.51 | 36.48 | 0 |
| 64 | U2 | MA | combined | 44.22 | 59.98 | 65.80 | 78.37 | 18608 |
| 64 | U2 | MD | A0 | 62.79 | 76.54 | 23.51 | 36.48 | 0 |
| 64 | U2 | MD | combined | 62.85 | 76.58 | 65.80 | 78.37 | 38927 |
| 96 | U1 | MA | A0 | 34.37 | 50.00 | 28.97 | 43.21 | 0 |
| 96 | U1 | MA | combined | 34.39 | 50.02 | 52.44 | 67.96 | 21259 |
| 96 | U1 | MD | A0 | 64.74 | 78.29 | 29.69 | 44.21 | 0 |
| 96 | U1 | MD | combined | 65.74 | 79.01 | 52.44 | 67.96 | 427534 |
| 96 | U2 | MA | A0 | 37.70 | 53.37 | 33.15 | 47.42 | 0 |
| 96 | U2 | MA | combined | 37.71 | 53.38 | 66.73 | 79.09 | 13255 |
| 96 | U2 | MD | A0 | 66.54 | 79.56 | 34.62 | 49.63 | 0 |
| 96 | U2 | MD | combined | 67.19 | 80.01 | 66.73 | 79.09 | 271431 |

## Evaluation by fold · sampled slices, selected global K, primary U1/M-A

| Fold | Cases | A0 liver | Combined liver | A0 spleen | Combined spleen | Overlap voxels |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 21 | 63.77 | 66.03 | 4.33 | 38.65 | 207492 |
| 1 | 21 | 55.40 | 55.48 | 23.07 | 50.54 | 10285 |
| 2 | 20 | 61.49 | 63.49 | 4.00 | 36.32 | 205253 |
| 3 | 20 | 64.56 | 66.64 | 3.28 | 36.53 | 237533 |
| 4 | 21 | 65.01 | 66.79 | 4.43 | 42.65 | 159501 |

## Calibration and interpretation

Of 128 DEV cases, 25 were reserved before label access for independent K calibration and excluded from evaluation; 103 contributed to reported estimates. Each calibration case was scored using provisional mappings fitted on calibration cases outside its fold only. K_STAR.sha256 was written before evaluation labels opened. Evaluation mappings used original outer-training cases only. Paired intervals resample the 103 evaluation patients 10,000 times, seed 20261112. Fold-specific training winners in OUTER_TRAIN_DIAGNOSTIC files are descriptive. Class eligibility for the ROI is listed per fold/K/render in EVAL_MAPS files and ROI_CLASSES.csv. ROI bracket: body bounds computed from HU>-500 with disk opening and largest component, lower x boundary at 45% and lower y at 30%, stopping at the body right/bottom extent (patient-left/posterior under sealed orientation). Empty body fallback uses whole slice. No text prompt, threshold, head or morphology enters the decision. U2 filters the one-hot cluster channels then takes argmax.

Round 26 reported 72.205% refined prompt-named ROI spleen IoU and 52.010% hard label-assisted spleen IoU at K48. The current fixed K48 hard result is 52.557% (-19.648 and +0.547 points respectively). These are contextual gaps. Evaluation cohort, slice scope and refinement differ; this design does not isolate a causal cost for removing prompts.

## Artifacts and limitations

CASES.csv contains per-case results. SUMMARY.csv includes every fold/K/render/mapping, spleen fragmentation (clusters each carrying >5% of total GT spleen voxels), empty-label FP pixels and slice counts. FAILURES.csv lists worst five and every case below 40 by organ and configuration. Single selected-K native maps for evaluation cases are in ~/stego_scratch/round30/combined_maps, stored in case/slice order with four 2-bit pixels per byte along x (least-significant first; 0 background, 1 spleen, 2 liver). The spleen receives every contested voxel. Direct pixel counts were verified against paired-cluster sufficient statistics. REPORT manifest in MANIFEST.sha256.

UNVERIFIED: locked-test and all-slice generalization, between-seed variability, and a matched prompt-only ablation. True patient identity remains unverified beyond the duplicate-safe metadata grouping. No head training.

## Hard-map diagnostics · every third slice, primary U1/M-A

| Organ | Worst five cases (IoU %) | Cases below 40% | FP pixels on empty slices | Empty slices with FP / total |
|---|---|---:|---:|---:|
| Liver | amos_0160 (25.90), amos_0006 (33.43), amos_0083 (33.71), amos_0141 (39.23), amos_0257 (40.86) | 4 | 52,265 | 29 / 3,679 |
| Spleen | amos_0225 (4.55), amos_0064 (7.42), amos_0167 (9.04), amos_0075 (11.97), amos_0154 (14.21) | 45 | 1,305,247 | 1,038 / 4,387 |

Mean clusters carrying more than 5% of each case's spleen were 4.02 whole-frame and 2.99 inside the ROI. The overlap rule assigned 820,064 contested voxels to spleen.

## Run verification and label access

Whole-frame replay matched all 1,016,848 assignments across 20 held-out combinations. The K48 ROI replay matched 184,320 float32 centre coefficients across 5 folds. Runtime projection was 4–7 h under a 12 h cap. Elapsed time through reporting was 2.99 h. Minimum logged scratch capacity was 23.35 GiB. The member ledger records 640 DEV volume opens. TEST and MRI opens were zero.
